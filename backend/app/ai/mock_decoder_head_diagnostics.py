"""Phase 5F non-mutating binary decoder/head diagnostics; NEVER a candidate.

All observations are read-only. Gradient inspection is permitted only AFTER
the entire replay passes fidelity. No optimizer, backward(), probe or fix here.
"""
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from backend.app.ai.mock_binary_diagnostic import assert_binary_model, forward_binary, binary_scores
from backend.app.ai.mock_binary_dice_retry import DiceHeavyLoss

EPOCHS = (0, 10, 25, 50, 75, 100)
ATOL = 1e-6
RTOL = 1e-5
REPORT_E = 'docs/training/mock_phase_5e_dice_heavy_retry_report.json'
REPORT_E_SHA256 = 'f5ba98c947abde47cbf57c31ce95bba85d7a26fd9c1dd502368f3c01ceee75e4'
RUN_E = 'docs/training/development/mock_phase_5e/20261020_dice_heavy_v1'
MISMATCH = 'REPLAY MISMATCH'


class ReplayMismatch(ValueError):
    pass


def compare_tree(actual, expected, *, path='root', atol=ATOL, rtol=RTOL):
    """Exact IDs/counts/booleans/nulls; finite floats use predeclared tolerance."""
    errors = []
    def visit(a, b, key):
        if isinstance(b, dict):
            if not isinstance(a, dict) or a.keys() != b.keys():
                errors.append(key + ': dictionary keys differ')
                return
            for k in b:
                visit(a[k], b[k], key + '.' + k)
        elif isinstance(b, (list, tuple)):
            if not isinstance(a, (list, tuple)) or len(a) != len(b):
                errors.append(key + ': sequence differs')
                return
            for i, (x, y) in enumerate(zip(a, b)):
                visit(x, y, key + f'[{i}]')
        elif type(b) is float:
            if type(a) not in (float, int) or not math.isfinite(a) or not math.isfinite(b) or abs(a - b) > atol + rtol * abs(b):
                errors.append(key + ': finite numeric tolerance exceeded')
        elif type(a) is not type(b) or a != b:
            errors.append(key + ': exact value differs')
    visit(actual, expected, path)
    if errors:
        raise ReplayMismatch('; '.join(errors[:12]))
    return {'matched': True, 'absolute_tolerance': atol, 'relative_tolerance': rtol}


def require_fidelity(fidelity):
    if not isinstance(fidelity, dict) or fidelity.get('status') != 'PASS' or fidelity.get('epochs_verified') != 101:
        raise ReplayMismatch('Complete 101-row replay fidelity required BEFORE diagnostics')


def distribution(value):
    value = value.detach().double().cpu().flatten()
    if not torch.isfinite(value).all():
        raise ValueError('Nonfinite diagnostic observation')
    if not value.numel():
        return {'count': 0, **{k: None for k in ('mean', 'std', 'min', 'median', 'p05', 'p50', 'p95', 'max')}}
    q = torch.quantile(value, torch.tensor([.05, .5, .95], dtype=torch.float64))
    return {'count': value.numel(), 'mean': float(value.mean()), 'std': float(value.std(unbiased=False)),
        'min': float(value.min()), 'median': float(q[1]), 'p05': float(q[0]), 'p50': float(q[1]),
        'p95': float(q[2]), 'max': float(value.max())}


def vector_stats(value):
    value = value.detach().double().cpu().flatten()
    if not torch.isfinite(value).all() or value.numel() == 0:
        raise ValueError('Finite nonempty diagnostic gradient vector required')
    norm = float(torch.linalg.vector_norm(value))
    return {'elements': value.numel(), 'l2_norm': norm, 'rms_norm': norm / math.sqrt(value.numel()),
        'nonzero_fraction': float((value != 0).double().mean()), 'finite': True}


def cosine(a, b):
    a, b = a.detach().double().cpu().flatten(), b.detach().double().cpu().flatten()
    denominator = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    return float(torch.dot(a, b) / denominator) if denominator > 0 else None


def coverage_masks(target, valid, size):
    """Area-coverage observational regions ONLY; never modifies training masks."""
    fg = F.adaptive_avg_pool2d((target & valid).float()[None, None], size)[0, 0]
    covered = F.adaptive_avg_pool2d(valid.float()[None, None], size)[0, 0]
    return fg > 0, (covered > 0) & (fg == 0), covered > 0, fg


def feature_regions(value, target, valid):
    value = value.detach()[0].double().cpu()
    fg, bg, support, coverage = coverage_masks(target.cpu(), valid.cpu(), value.shape[-2:])
    def region(mask):
        x = value[:, mask]
        if not x.shape[1]:
            return {'pixels': 0, 'channel_mean': None, 'channel_std': None, 'spatial_variance': None,
                'l2_norm': None, 'zero_fraction': None, 'zero_feature_vector_fraction': None, 'finite': True}
        return {'pixels': x.shape[1], 'channel_mean': x.mean(1).tolist(), 'channel_std': x.std(1, unbiased=False).tolist(),
            'spatial_variance': float(x.var(1, unbiased=False).mean()), 'l2_norm': float(torch.linalg.vector_norm(x)),
            'zero_fraction': float((x == 0).double().mean()),
            'zero_feature_vector_fraction': float((x == 0).all(0).double().mean()), 'finite': bool(torch.isfinite(x).all())}
    inside, outside = region(fg), region(bg)
    distance = similarity = None
    if inside['pixels'] and outside['pixels']:
        a, b = value[:, fg].mean(1), value[:, bg].mean(1)
        distance, similarity = float(torch.linalg.vector_norm(a - b)), cosine(a, b)
    return {'shape': [1, *value.shape], 'finite': bool(torch.isfinite(value).all()),
        'channel_mean': value.mean((1, 2)).tolist(), 'channel_std': value.flatten(1).std(1, unbiased=False).tolist(),
        'spatial_variance': float(value.flatten(1).var(1, unbiased=False).mean()),
        'l2_norm': float(torch.linalg.vector_norm(value)), 'gt_foreground': inside, 'valid_non_gt': outside,
        'complete_good_image': region(support) if not target.any() else None,
        'mean_feature_vector_distance': distance, 'cosine_similarity': similarity,
        'within_gt_variance': inside['spatial_variance'], 'outside_gt_variance': outside['spatial_variance'],
        'covered_gt_cells': int(fg.sum()), 'valid_support_cells': int(support.sum()),
        'mean_gt_coverage_in_gt_cells': float(coverage[fg].mean()) if fg.any() else None,
        'region_policy': 'At lower resolution, adaptive-area GT coverage>0; non-GT excludes mixed GT cells. Not a new training label or receptive-field attribution.'}


def activation_stats(value, target, valid):
    x = value.detach().double().cpu()
    regions = feature_regions(value, target, valid)
    return {'shape': list(x.shape), 'spatial_resolution': list(x.shape[-2:]), 'channels': x.shape[1],
        'mean': float(x.mean()), 'std': float(x.std(unbiased=False)), 'zero_fraction': float((x == 0).double().mean()),
        'min': float(x.min()), 'max': float(x.max()), 'spatial_variance': regions['spatial_variance'],
        'finite': bool(torch.isfinite(x).all()), 'regions': regions}


def state_digest(model, *, gradients=False):
    h = hashlib.sha256()
    values = model.named_parameters() if gradients else model.state_dict().items()
    for name, value in values:
        h.update(name.encode())
        if gradients:
            value = value.grad
        if value is None:
            h.update(b'NONE')
        else:
            array = value.detach().cpu().contiguous().numpy()
            h.update(str(array.dtype).encode())
            h.update(str(array.shape).encode())
            h.update(array.tobytes())
    return h.hexdigest()


def head_trajectory(model):
    w, b = model.head.weight.detach().double().cpu()[:, :, 0, 0], model.head.bias.detach().double().cpu()
    difference = w[1] - w[0]
    return {'background_weights_norm': float(torch.linalg.vector_norm(w[0])),
        'defect_weights_norm': float(torch.linalg.vector_norm(w[1])), 'background_bias': float(b[0]),
        'defect_bias': float(b[1]), 'bias_difference': float(b[1] - b[0]),
        'weight_difference_norm': float(torch.linalg.vector_norm(difference)),
        'weight_difference': difference.tolist(), 'positive_weight_differences': int((difference > 0).sum()),
        'nonpositive_weight_differences': int((difference <= 0).sum()),
        'all_weight_differences_nonpositive': bool((difference <= 0).all())}


class ActivationCapture:
    """Read-only hooks keep the existing autograd graph; do not detach skips."""
    def __init__(self, model):
        self.model, self.tensors, self.inputs, self.handles = model, {}, {}, []

    def __enter__(self):
        modules = {'encoder.stem': self.model.encoder.relu,
            **{f'encoder.layer{i}': getattr(self.model.encoder, f'layer{i}') for i in range(1, 5)},
            **{f'decoder.{i}': block for i, block in enumerate(self.model.decoder)},
            'head.pre_relu': self.model.decoder[4].layers[4], 'head': self.model.head}
        def output_hook(name):
            def observe(module, args, kwargs, output):
                if name in self.tensors:
                    raise ValueError('Unexpected repeated diagnostic module invocation: ' + name)
                self.tensors[name] = output
                self.inputs[name] = (args, kwargs)
                return None
            return observe
        for name, module in modules.items():
            self.handles.append(module.register_forward_hook(output_hook(name), with_kwargs=True))
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()


def spatial_gradient(value, target, valid):
    value = value.detach()[0].double().cpu()
    fg, bg, covered, _ = coverage_masks(target.cpu(), valid.cpu(), value.shape[-2:])
    def region(mask):
        x = value[:, mask]
        if not x.numel():
            return None
        s = vector_stats(x)
        s.update(pixels=int(mask.sum()), mean_signed=float(x.mean()), mean_absolute=float(x.abs().mean()),
            mean_pixel_l2=float(torch.linalg.vector_norm(x, dim=0).mean()),
            channel_mean=x.mean(1).tolist())
        return s
    return {'gt_foreground': region(fg), 'valid_non_gt': region(bg),
        'complete_good_image': region(covered) if not target.any() else None,
        'mask_policy': 'Same observational area-coverage regions as feature diagnostics; padding excluded'}


def gradient_pair(ce, dice, combined):
    total = ce + dice
    if not torch.allclose(combined, total, atol=1e-6, rtol=1e-4):
        raise ValueError('Gradient decomposition linearity failed')
    similarity = cosine(ce, dice)
    return {'weighted_ce': vector_stats(ce), 'weighted_dice': vector_stats(dice),
        'combined': vector_stats(combined), 'ce_dice_cosine': similarity,
        'oppose': similarity < 0 if similarity is not None else None,
        'decomposition_sum_max_abs_error': float((combined - total).abs().max()),
        'weighting': '0.25 CE and 0.75 Dice; combined uses the SAME original objective'}


def inspect_sample(model, raw, *, split_sha256, device, epoch, fidelity, gradients):
    """Direct logits/features and autograd.grad ONLY; never touches .grad."""
    require_fidelity(fidelity)
    if epoch not in EPOCHS:
        raise ValueError('Only approved snapshot epochs allowed')
    assert_binary_model(model)
    before, before_grad = state_digest(model), state_digest(model, gradients=True)
    modes = [m.training for m in model.modules()]
    cpu_rng = torch.random.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
    model.eval()
    try:
        with torch.enable_grad(), ActivationCapture(model) as capture:
            logits, batch, target_b = forward_binary(model, raw, split_sha256, device)
            target, valid = target_b[0].bool(), batch.valid_pixels[0]
            if gradients and not target[valid].any():
                raise ValueError('Gradient decomposition is NG-only')
            head_input = capture.inputs['head'][0][0]
            pre_relu = capture.tensors['head.pre_relu']
            if logits is not capture.tensors['head'] or head_input is not capture.tensors['decoder.4']:
                raise ValueError('Unexpected transformation/alias at final head')
            scores, labels = binary_scores(logits, target_b, batch.valid_pixels)
            fg, bg = labels == 1, labels == 0
            logit_stats = {}
            for name, x in (('z_background', scores[:, 0]), ('z_defect', scores[:, 1]), ('raw_logit_margin', scores[:, 1] - scores[:, 0])):
                logit_stats[name] = {'gt_foreground': distribution(x[fg]), 'valid_non_gt': distribution(x[bg]),
                    'complete_good_image': distribution(x) if not fg.any() else None}
            trajectory = head_trajectory(model)
            delta = model.head.weight[1] - model.head.weight[0]
            contribution = (head_input[0] * delta).sum(0)
            reconstructed = contribution + model.head.bias[1] - model.head.bias[0]
            raw_margin = logits[0, 1] - logits[0, 0]
            if not torch.allclose(reconstructed, raw_margin, atol=1e-5, rtol=1e-5):
                raise ValueError('Actual head/logit algebra failed')
            stages = {name: activation_stats(x, target, valid) for name, x in capture.tensors.items() if name != 'head'}
            skip_names = ('encoder.layer3', 'encoder.layer2', 'encoder.layer1', 'encoder.stem')
            path = []
            for i, skip_name in enumerate((*skip_names, None)):
                args, kwargs = capture.inputs[f'decoder.{i}']
                skip = args[1] if len(args) > 1 else None
                expected_skip = capture.tensors[skip_name] if skip_name else None
                if skip is not expected_skip:
                    raise ValueError('Skip connection identity mismatch')
                expected_size = expected_skip.shape[-2:] if expected_skip is not None else (256, 256)
                if tuple(capture.tensors[f'decoder.{i}'].shape[-2:]) != tuple(expected_size):
                    raise ValueError('Decoder output-size mismatch')
                path.append({'stage': i, 'input_shape': list(args[0].shape),
                    'skip': skip_name, 'skip_shape': list(skip.shape) if skip is not None else None,
                    'skip_requires_grad': skip.requires_grad if skip is not None else None,
                    'output_shape': list(capture.tensors[f'decoder.{i}'].shape),
                    'interpolation': 'bilinear', 'align_corners': False, 'size': list(expected_size),
                    'explicit_final_size_kwarg': list(kwargs['size']) if 'size' in kwargs else None})
            gradient_result = None
            if gradients:
                parts = DiceHeavyLoss().components(logits, target_b, batch.valid_pixels)
                named_parameters = list(model.named_parameters())
                names = [n for n, p in named_parameters if n.startswith(('head.', 'decoder.4.', 'decoder.3.', 'encoder.layer4.1.'))]
                params = [p for n, p in named_parameters if n in names]
                feature_names = ('encoder.stem', 'encoder.layer1', 'encoder.layer2', 'encoder.layer3',
                    'encoder.layer4', 'decoder.0', 'decoder.1', 'decoder.2', 'decoder.3', 'decoder.4', 'head.pre_relu', 'head')
                tensors = [capture.tensors[n] for n in feature_names]
                inputs = params + tensors
                losses = (0.25 * parts['cross_entropy'], 0.75 * parts['foreground_dice_loss'], parts['total'])
                # Partition CE without reweighting: both divided by ALL valid pixels.
                per_pixel_ce = F.cross_entropy(scores, labels, reduction='none')
                ce_spatial = {}
                small_inputs = (head_input, pre_relu, logits, model.head.weight, model.head.bias)
                for region_name, mask in (('gt', fg), ('non_gt', bg)):
                    component = 0.25 * per_pixel_ce[mask].sum() / labels.numel()
                    g = torch.autograd.grad(component, small_inputs, retain_graph=True, allow_unused=False)
                    ce_spatial[region_name] = {'loss_contribution': float(component.detach()),
                        'head_input': spatial_gradient(g[0], target, valid),
                        'pre_final_relu': spatial_gradient(g[1], target, valid),
                        'logits': spatial_gradient(g[2], target, valid),
                        'head_weight_gradient_l2': float(torch.linalg.vector_norm(g[3].detach())),
                        'head_bias_gradients': g[4].detach().cpu().tolist()}
                observations = []
                for i, loss in enumerate(losses):
                    g = torch.autograd.grad(loss, inputs, retain_graph=i < 2, allow_unused=False)
                    if any(not torch.isfinite(x).all() for x in g):
                        raise ValueError('Nonfinite diagnostic gradient')
                    observations.append(g)
                count = len(params)
                groups = {}
                for group, prefix in (('last_decoder_block', 'decoder.4.'), ('previous_decoder_block', 'decoder.3.'), ('encoder_late_block', 'encoder.layer4.1.')):
                    positions = [i for i, n in enumerate(names) if n.startswith(prefix)]
                    vectors = [torch.cat([g[i].detach().flatten() for i in positions]) for g in observations]
                    groups[group] = gradient_pair(*vectors)
                iw, ib = names.index('head.weight'), names.index('head.bias')
                for channel, name in enumerate(('head_background_channel', 'head_defect_channel')):
                    vectors = [torch.cat((g[iw][channel].detach().flatten(), g[ib][channel].detach().reshape(1))) for g in observations]
                    groups[name] = gradient_pair(*vectors)
                    groups[name]['bias_gradient_signed'] = {k: float(g[ib][channel].detach()) for k, g in zip(('weighted_ce', 'weighted_dice', 'combined'), observations)}
                    groups[name]['weight_gradient_l2'] = {k: float(torch.linalg.vector_norm(g[iw][channel].detach())) for k, g in zip(('weighted_ce', 'weighted_dice', 'combined'), observations)}
                spatial = {}
                for i, name in enumerate(feature_names):
                    gradients_here = [g[count + i] for g in observations]
                    spatial[name] = {k: spatial_gradient(g, target, valid) for k, g in zip(('weighted_ce', 'weighted_dice', 'combined'), gradients_here)}
                    # Region-restricted directional comparison, not just a total norm.
                    fmask, bmask, _, _ = coverage_masks(target, valid, gradients_here[0].shape[-2:])
                    spatial[name]['ce_dice_cosine_gt'] = cosine(gradients_here[0][0, :, fmask], gradients_here[1][0, :, fmask]) if fmask.any() else None
                    spatial[name]['ce_dice_cosine_non_gt'] = cosine(gradients_here[0][0, :, bmask], gradients_here[1][0, :, bmask]) if bmask.any() else None
                gradient_result = {'groups': groups, 'spatial': spatial, 'ce_gt_non_gt_partition': ce_spatial,
                    'ce_partition_policy': '0.25 * sum CE(region) / total valid pixels; GT+nonGT reconstruct original weighted CE. Diagnostic only.',
                    'optimizer_updates': 0, 'uses_autograd_grad': True, 'parameter_grad_accumulation': False}
            masks = {'gt_foreground': target & valid, 'valid_non_gt': ~target & valid}
            nonnegative = bool((head_input.detach() >= 0).all())
            result = {'epoch': epoch, 'sample_id': batch.sample_ids[0], 'is_good': not bool(fg.any()),
                'raw_logits_source': 'Direct model forward; never inverse probability',
                'raw_logits_shape': list(logits.shape), 'logit_statistics': logit_stats,
                'head_input': feature_regions(head_input, target, valid),
                'head_pre_relu': feature_regions(pre_relu, target, valid), 'stages': stages,
                'spatial_path': path, 'head_parameters': trajectory,
                'linear_feature_contribution_to_margin': {k: distribution(contribution[m]) for k, m in masks.items()},
                'head_algebra_max_abs_error': float((reconstructed - raw_margin).abs().max().detach()),
                'head_input_nonnegative': nonnegative,
                'global_margin_upper_bound_certificate': {
                    'applicable': nonnegative and trajectory['all_weight_differences_nonpositive'],
                    'upper_bound': trajectory['bias_difference'] if nonnegative and trajectory['all_weight_differences_nonpositive'] else None,
                    'proof': 'If h>=0 and every (w_defect-w_background)<=0, raw margin=(w1-w0).h+(b1-b0)<=b1-b0. This is algebra at observed parameters, not a causal intervention.'},
                'structural_audit': {'head_input_shape': list(head_input.shape), 'head_is_direct_raw_conv_output': True,
                    'activation_before_head': 'ReLU (decoder.4.layers.5)', 'normalization_before_final_activation': 'GroupNorm(1,16) (decoder.4.layers.4)',
                    'no_clamp_or_sigmoid_before_returned_logits': True, 'skip_identities_verified': True,
                    'skip_paths_require_grad': all(x['skip_requires_grad'] for x in path if x['skip'] is not None),
                    'unique_parameter_storage': len({p.untyped_storage().data_ptr() for p in model.parameters()}) == len(list(model.parameters())),
                    'bug_claim': None}, 'gradients': gradient_result}
            raw_logits = logits.detach().cpu().numpy().copy()
        if state_digest(model) != before or state_digest(model, gradients=True) != before_grad:
            raise ValueError('Diagnostic changed weights/buffers/.grad state')
        if not torch.equal(cpu_rng, torch.random.get_rng_state()) or any(not torch.equal(a, b) for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all() if cuda_rng else [])):
            raise ValueError('Diagnostic changed RNG state')
        result['non_mutating_verified'] = True
        return result, raw_logits
    finally:
        for module, mode in zip(model.modules(), modes):
            module.training = mode


def save_checkpoint(path, model, *, epoch, metadata):
    if epoch not in EPOCHS:
        raise ValueError('Only six approved checkpoint epochs allowed')
    payload = {'schema': 'MOCK_PHASE_5F_DIAGNOSTIC_ONLY_V1', 'epoch': epoch,
        'release_eligible': False, 'production_candidate': False, 'diagnostic_only': True,
        'registered': False, 'resumable_training_checkpoint': False,
        'metadata': metadata, 'model_state': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    if any(not torch.isfinite(v).all() for v in payload['model_state'].values()):
        raise ValueError('Nonfinite checkpoint forbidden')
    with Path(path).open('xb') as stream:
        torch.save(payload, stream)


def load_checkpoint(path, model, *, epoch):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if (payload.get('schema') != 'MOCK_PHASE_5F_DIAGNOSTIC_ONLY_V1' or payload.get('epoch') != epoch
            or payload.get('release_eligible') is not False or payload.get('production_candidate') is not False
            or payload.get('diagnostic_only') is not True or payload.get('registered') is not False):
        raise ValueError('Unregistered diagnostic-only checkpoint required')
    model.load_state_dict(payload['model_state'], strict=True)
    assert_binary_model(model)
    return payload['metadata']


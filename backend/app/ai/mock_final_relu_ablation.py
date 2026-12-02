"""Phase 5G ONLY: final decoder ReLU -> Identity, no other training change."""
from dataclasses import replace
import math
import torch
from torch import nn
from torch.utils.data import DataLoader

from backend.app.ai.mock_binary_diagnostic import (
    BinaryDiagnosticUNet, BinaryTaxonomy, BinaryMetrics, assert_binary_model,
    assert_binary_dataset, remap_binary, binary_scores, check_binary_optimizer,
)
from backend.app.ai.mock_binary_dice_retry import DiceHeavyLoss
from backend.app.ai.mock_model_baseline import _seal_loader_batch, validate_baseline_batch
from backend.app.ai.mock_segmentation_dataset import make_mock_dataloader
from backend.app.ai.mock_training_loop import check_finite_gradients
from backend.app.ai.mock_decoder_head_diagnostics import (
    distribution, feature_regions, vector_stats, spatial_gradient, state_digest, head_trajectory,
)

PASSED = 'A. FINAL RELU ABLATION PASSED OVERFIT GATE'
REMOVED = 'B. FINAL RELU ABLATION REMOVED FEATURE/GRADIENT COLLAPSE BUT OVERFIT GATE STILL FAILED'
PERSISTED = 'C. FINAL RELU ABLATION DID NOT REMOVE THE OBSERVED BOTTLENECK'
HURT = 'D. FINAL RELU ABLATION HURT'
INCONCLUSIVE = 'E. INCONCLUSIVE'
CLASSIFICATION_RULE = (
    'Predeclared priority: E on incomplete/nonfinite/software evidence; A on the '
    'original three-consecutive-epoch gate. Otherwise D if final Good FG fraction '
    'exceeds 0.002 (or both pooled hard metrics regress with one strict decrease). '
    'Otherwise B if all three final NG images have zero all-channel-zero GT pixel '
    'fraction, GT feature L2>0 and nonzero, exactly transmitted GroupNorm/head-input '
    'GT gradients. Otherwise C if any NG retains a zero-feature GT pixel or zero '
    'GT gradient; otherwise E. Descriptive causal interpretation on four TRAIN '
    'samples only, not production criteria.'
)


class IdentityBinaryUNet(BinaryDiagnosticUNet):
    """The only layer replacement is parameter-free and consumes no RNG."""
    def __init__(self):
        super().__init__()
        self.decoder[4].layers[5] = nn.Identity()


def build_identity_baseline(*, seed=42):
    if type(seed) is not int or seed != 42:
        raise ValueError('Exact approved seed42 required')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = IdentityBinaryUNet()
    return model.eval()


def assert_identity_model(model):
    if (type(model) is not IdentityBinaryUNet or model.taxonomy != BinaryTaxonomy()
            or model.decoder_channels != (128,64,32,16,16) or not model.freeze_encoder_batchnorm
            or model.encoder_weights_sha256 is None or type(model.head) is not nn.Conv2d
            or model.head.out_channels != 2 or model.head.kernel_size != (1,1)
            or any(p.dtype != torch.float32 for p in model.parameters())):
        raise ValueError('Isolated exact FP32 Identity binary variant required')
    for i, block in enumerate(model.decoder):
        expected = (nn.Conv2d, nn.GroupNorm, nn.ReLU, nn.Conv2d, nn.GroupNorm,
                    nn.Identity if i == 4 else nn.ReLU)
        if tuple(type(x) for x in block.layers) != expected:
            raise ValueError('ONLY final decoder ReLU may change')
    if torch.is_autocast_enabled() or torch.is_autocast_enabled('cpu'):
        raise ValueError('AMP forbidden')


def initialization_control(model, baseline, nine, anomaly_modules):
    assert_identity_model(model)
    assert_binary_model(baseline)
    current, reference = model.state_dict(), baseline.state_dict()
    if current.keys() != reference.keys() or any(not torch.equal(current[k], reference[k]) for k in current):
        raise ValueError('Initial encoder/decoder/head weights or buffers changed')
    left, right = dict(model.named_modules()), dict(baseline.named_modules())
    differences = [(n, type(right[n]).__name__, type(left[n]).__name__) for n in right if n and type(left[n]) is not type(right[n])]
    if differences != [('decoder.4.layers.5', 'ReLU', 'Identity')] or left.keys() != right.keys():
        raise ValueError('Only final activation structural difference allowed')
    counts = [sum(p.numel() for p in m.parameters()) for m in (model, baseline)]
    if counts != [12460898,12460898] or nine.head.out_channels != 9:
        raise ValueError('Unchanged parameter count and nine-class control required')
    stores = lambda modules: {p.untyped_storage().data_ptr() for m in modules for p in m.parameters()}
    own = stores([model])
    controls = {'phase5e_model': [baseline], 'nine_class_model': [nine], 'anomaly_encoder': list(anomaly_modules)}
    independent = {k: not bool(own & stores(v)) for k,v in controls.items()}
    if not all(independent.values()):
        raise ValueError('Shared parameter storage with control/anomaly model forbidden')
    return {'all_state_dict_tensors_bitwise_equal_phase5e_seed42': True,
        'encoder_equal': True, 'decoder_equal': True, 'head_weight_bias_equal': True,
        'parameter_count': counts[0], 'baseline_parameter_count': counts[1],
        'only_structural_difference': [list(x) for x in differences],
        'independent_parameter_storage': independent, 'bias_manually_changed': False,
        'rng_free_replacement': True}


def forward_identity(model, raw, split_sha256, device):
    assert_identity_model(model)
    batch = _seal_loader_batch(raw, split_sha256)
    batch = replace(batch, image=batch.image.to(device), mask=batch.mask.to(device), valid_pixels=batch.valid_pixels.to(device))
    validate_baseline_batch(batch)  # Original nine-class mask stays sealed and unchanged.
    target = remap_binary(batch.mask)
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    if not torch.equal(model.rgb_mean, mean) or not torch.equal(model.rgb_std, std):
        raise ValueError('Exactly-once ImageNet normalization contract changed')
    expected, calls = (batch.image - mean) / std, []
    def check_input(module, args):
        calls.append(True)
        if not torch.equal(args[0], expected):
            raise ValueError('Exactly-once ImageNet normalization violated')
    handle = model.encoder.conv1.register_forward_pre_hook(check_input)
    try:
        logits = model(batch.image)
        if logits.shape != (1, 2, 256, 256) or len(calls) != 1:
            raise ValueError('Binary raw output shape/normalization call count invalid')
        binary_scores(logits, target, batch.valid_pixels)
        return logits, batch, target
    finally:
        handle.remove()


def build_identity_optimizer(model):
    assert_identity_model(model)
    return torch.optim.AdamW([
        {'params': list(model.encoder.parameters()), 'lr': 3e-5, 'name': 'encoder'},
        {'params': list(model.decoder.parameters()) + list(model.head.parameters()), 'lr': 3e-4, 'name': 'decoder_head'},
    ], weight_decay=0.01)


def train_identity_epoch(model, dataset, criterion, optimizer, *, device, epoch):
    assert_binary_dataset(dataset)
    assert_identity_model(model)
    if type(criterion) is not DiceHeavyLoss or type(epoch) is not int or not 1 <= epoch <= 100:
        raise ValueError('Unweighted binary loss and bounded epoch required')
    check_binary_optimizer(model, optimizer)
    dataset.set_epoch(epoch)
    previous, losses, gradient_tensors = model.training, [], 0
    sample_order = []
    try:
        model.train(True)
        with torch.enable_grad():
            for raw in make_mock_dataloader(dataset, batch_size=1, num_workers=0):
                sample_order.append(raw['sample_id'][0])
                optimizer.zero_grad(set_to_none=True)
                logits, batch, target = forward_identity(model, raw, dataset.source.split_sha256, device)
                parts = criterion.components(logits, target, batch.valid_pixels)
                loss = parts['total']
                if loss.ndim != 0 or not torch.isfinite(loss):
                    raise ValueError('Nonfinite/nonscalar loss; optimizer step forbidden')
                loss.backward()
                gradient_tensors = check_finite_gradients(model)
                optimizer.step()
                check_binary_optimizer(model, optimizer)
                losses.append({k: float(v.detach()) for k, v in parts.items()})
        if len(losses) != 4:
            raise ValueError('Exactly four samples/steps per tiny TRAIN epoch required')
        return {**{k: sum(row[k] for row in losses) / 4 for k in losses[0]},
            'optimizer_steps': 4, 'finite_gradient_parameter_tensors': gradient_tensors,
            'sample_order': sample_order}
    finally:
        optimizer.zero_grad(set_to_none=True)
        model.train(previous)


@torch.no_grad()
def evaluate_identity_tiny(model, dataset, *, device, epoch, capture_maps=False):
    assert_binary_dataset(dataset)
    assert_identity_model(model)
    previous, criterion, metrics = model.training, DiceHeavyLoss(), BinaryMetrics()
    losses, rows, maps = [], [], []
    try:
        model.eval()
        for raw in DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0):
            logits, batch, target = forward_identity(model, raw, dataset.source.split_sha256, device)
            parts = criterion.components(logits, target, batch.valid_pixels)
            losses.append({k: float(v) for k, v in parts.items()})
            metrics.update(logits, target, batch.valid_pixels)
            individual = BinaryMetrics()
            individual.update(logits, target, batch.valid_pixels)
            computed = individual.compute()
            scores, labels = binary_scores(logits, target, batch.valid_pixels)
            probability = scores.softmax(1)[:, 1]
            fg, bg = labels == 1, labels == 0
            predicted = computed['per_class']['defect']['predicted_pixels']
            matrix = computed['confusion_matrix']
            row = {'tp': matrix[1][1], 'fp': matrix[0][1], 'fn': matrix[1][0],
                'max_foreground_probability': float(probability.max()),
                'derived_probability_margin_inside_gt': float((2 * probability[fg] - 1).mean()) if fg.any() else None,
                'derived_probability_margin_max': float((2 * probability - 1).max()),
                'epoch': epoch, 'sample_id': batch.sample_ids[0], 'fabric_id': raw['fabric_id'][0],
                'source_class_id': int(raw['class_id'][0]), 'is_good': bool(raw['is_good'][0]),
                'valid_pixels': computed['valid_pixels'], 'gt_foreground_pixels': int(fg.sum()),
                'predicted_foreground_pixels': predicted, 'predicted_foreground_fraction': predicted / computed['valid_pixels'],
                'dice': computed['foreground_dice'], 'iou': computed['foreground_iou'],
                'recall': computed['foreground_recall'], 'precision': computed['per_class']['defect']['precision'],
                'confusion_matrix': computed['confusion_matrix'], **losses[-1],
                'foreground_probability_inside_gt': float(probability[fg].mean()) if fg.any() else None,
                'foreground_probability_outside_gt': float(probability[bg].mean()) if bg.any() else None,
                'finite_logits': True}
            rows.append(row)
            if capture_maps:
                maps.append({'sample_id': batch.sample_ids[0], 'image': batch.image[0].cpu(), 'target': target[0].cpu(),
                    'prediction': logits.argmax(1)[0].cpu(), 'valid': batch.valid_pixels[0].cpu(),
                    'foreground_probability': logits.softmax(1)[0, 1].cpu()})
        if len(rows) != 4:
            raise ValueError('Exactly four TRAIN evaluation rows required')
        summary = {k: sum(row[k] for row in losses) / 4 for k in losses[0]}
        summary.update(metrics=metrics.compute(), per_image=rows)
        return summary, maps
    finally:
        model.train(previous)

def inspect_identity(model, raw, *, split_sha256, device, epoch, gradients):
    """Read-only direct logits/features/autograd observation; no optimizer."""
    assert_identity_model(model)
    before, before_grad = state_digest(model), state_digest(model, gradients=True)
    modes = [m.training for m in model.modules()]
    cpu_rng = torch.random.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
    captured = {}
    def groupnorm_hook(module, args, output):
        captured['groupnorm'] = output
        return None
    def head_hook(module, args):
        captured['head_input'] = args[0]
        return None
    handles = [model.decoder[4].layers[4].register_forward_hook(groupnorm_hook),
               model.head.register_forward_pre_hook(head_hook)]
    model.eval()
    try:
        with torch.enable_grad():
            logits, batch, target_b = forward_identity(model, raw, split_sha256, device)
            target, valid = target_b[0].bool(), batch.valid_pixels[0]
            gn, feature = captured['groupnorm'], captured['head_input']
            if gn is not feature or feature.shape != (1,16,256,256):
                raise ValueError('Identity must directly transmit GroupNorm tensor to head')
            scores, labels = binary_scores(logits, target_b, batch.valid_pixels)
            fg, bg = labels == 1, labels == 0
            probability = scores.softmax(1)[:,1]
            stats = {name:{'gt_foreground':distribution(x[fg]),'valid_non_gt':distribution(x[bg]),
                'complete_good_image':distribution(x) if not fg.any() else None}
                for name,x in (('z_background',scores[:,0]),('z_defect',scores[:,1]),
                               ('raw_logit_margin',scores[:,1]-scores[:,0]))}
            gradient = None
            if gradients:
                if not fg.any():
                    raise ValueError('NG-only diagnostic gradient contract')
                parts = DiceHeavyLoss().components(logits, target_b, batch.valid_pixels)
                selected = [(n,p) for n,p in model.named_parameters() if n.startswith(('decoder.4.','head.'))]
                # Identity aliases the tensors: request ONE activation gradient, map to both names.
                values = torch.autograd.grad(parts['total'], [p for n,p in selected]+[feature], allow_unused=False)
                if any(not torch.isfinite(x).all() for x in values):
                    raise ValueError('Nonfinite diagnostic gradient')
                parameter_grads = dict(zip([n for n,p in selected], values[:-1]))
                vector = lambda prefix: torch.cat([v.detach().flatten() for n,v in parameter_grads.items() if n.startswith(prefix)])
                transmitted = spatial_gradient(values[-1], target, valid)
                gradient = {'groupnorm_output': transmitted, 'head_input': transmitted,
                    'same_activation_tensor': True, 'identity_gradient_exactly_equal': True,
                    'transmission_max_abs_error': 0.0, 'derivative': 1,
                    'final_decoder_parameters': vector_stats(vector('decoder.4.')),
                    'head_parameters': vector_stats(vector('head.')), 'optimizer_updates':0}
            row = {'epoch':epoch,'sample_id':batch.sample_ids[0],'is_good':not bool(fg.any()),
                'head_input_features':feature_regions(feature,target,valid),
                'groupnorm_output_features':feature_regions(gn,target,valid),
                'raw_logits':stats,'probability_inside_gt':float(probability[fg].mean()) if fg.any() else None,
                'probability_outside_gt':float(probability[bg].mean()) if bg.any() else None,
                'max_foreground_probability':float(probability.max()),'head_parameters':head_trajectory(model),
                'gradients':gradient,'raw_logits_source':'Direct replay forward, not inverse probabilities',
                'forward_precision':'FP32; detached descriptive statistics use CPU float64'}
            raw_logits = logits.detach().cpu().numpy().copy()
        if state_digest(model)!=before or state_digest(model,gradients=True)!=before_grad:
            raise ValueError('Inspection mutated weights/buffers/.grad')
        if not torch.equal(cpu_rng,torch.random.get_rng_state()) or any(not torch.equal(a,b) for a,b in zip(cuda_rng,torch.cuda.get_rng_state_all() if cuda_rng else [])):
            raise ValueError('Inspection changed RNG')
        row['non_mutating_verified']=True
        return row,raw_logits
    finally:
        for handle in handles:
            handle.remove()
        for module,mode in zip(model.modules(),modes):
            module.training=mode


def classify_ablation(final, final_diagnostics, *, succeeded, baseline_metrics, failure=None):
    if failure or len(final_diagnostics)!=4:
        return INCONCLUSIVE
    if succeeded:
        return PASSED
    good=[r for r in final['per_image'] if r['is_good']]
    if len(good)!=1 or not math.isfinite(good[0]['predicted_foreground_fraction']):
        return INCONCLUSIVE
    pairs=[(baseline_metrics[k],final['metrics'][k]) for k in ('foreground_dice','foreground_iou')]
    if any(a is None or b is None or not math.isfinite(a) or not math.isfinite(b) for a,b in pairs):
        return INCONCLUSIVE
    if good[0]['predicted_foreground_fraction']>0.002 or (all(b<=a for a,b in pairs) and any(b<a for a,b in pairs)):
        return HURT
    ng=[x for x in final_diagnostics if not x['is_good']]
    if len(ng)!=3 or any(not x.get('non_mutating_verified') for x in ng):
        return INCONCLUSIVE
    removed=all(x['head_input_features']['gt_foreground']['zero_feature_vector_fraction']==0
        and x['head_input_features']['gt_foreground']['l2_norm']>0
        and x['gradients'] is not None and x['gradients']['identity_gradient_exactly_equal']
        and x['gradients']['groupnorm_output']['gt_foreground']['l2_norm']>0 for x in ng)
    if removed:
        return REMOVED
    return PERSISTED


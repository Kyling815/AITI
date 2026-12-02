"""Phase 8 only: post_test_development=true; no TEST or production runtime.

Only the CE reduction changes. Dice is delegated verbatim to Phase 4.
An NG without any valid background is rejected (undefined prescribed CE_bg),
not silently renormalized. Canonical samples are checked before training.
"""
from itertools import islice
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from backend.app.ai.mock_mvp_training import (
    ARCHITECTURE, CLASSES, MANIFEST_SHA, SPLIT_SHA, SELECTION_RULE,
    assert_mvp, check_loader, forward_mvp, augment_metrics, good_statistics,
    state_digest, checkpoint_metadata as phase6_metadata,
)
from backend.app.ai.mock_training_loop import (
    MockMaskedLoss, MockMaskedMetrics, _masked_scores, _check_optimizer,
    check_finite_gradients,
)
from backend.app.ai.mock_checkpoint_io import atomic_write
from backend.app.services.mock_dataset_audit import is_link

FLAGS = dict(post_test_development=True, mock_only=True, production_eligible=False,
             registered=False, test_evaluated=False)
CLASSIFICATIONS = (
    'A. BALANCED CE CLEARLY IMPROVES MOCK MVP',
    'B. BALANCED CE RECOVERS RARE CLASSES WITH MIXED TRADE-OFFS',
    'C. BALANCED CE IMPROVES AGGREGATE METRICS BUT DOES NOT FIX CLASS COLLAPSE',
    'D. BALANCED CE DOES NOT HELP',
    'E. BALANCED CE HURTS THE MOCK MVP',
)


class BalancedCELoss(nn.Module):
    """B=1 only: NG .5CE_fg+.5CE_bg; Good CE_bg, never halved.

    Diagnostic CE_fg=None on Good; epoch FG CE averages NG images only.
    CE_bg averages all images. Outer total=.5CE_balanced+.5unchangedDice.
    """
    def __init__(self):
        super().__init__()
        self.original = MockMaskedLoss()

    def components(self, logits, target, valid_pixels):
        if logits.shape[0] != 1:
            raise ValueError('Fixed batch=1 balanced CE required')
        if self.original.class_weights is not None:
            raise ValueError('Class weights forbidden')
        scores, labels = _masked_scores(logits, target, valid_pixels)
        if torch.any((target < 0) | (target > 8)):
            raise ValueError('Invalid GT IDs, including padding')
        fg, bg = labels > 0, labels == 0
        if not bg.any():
            raise ValueError('NG with no valid background: prescribed CE_background undefined')
        per_pixel = F.cross_entropy(scores, labels, reduction='none')
        ce_bg = per_pixel[bg].mean()
        ce_fg = per_pixel[fg].mean() if fg.any() else None
        balanced = .5 * ce_fg + .5 * ce_bg if ce_fg is not None else ce_bg
        original = self.original.components(logits, target, valid_pixels)
        dice = original['foreground_dice_loss']  # EXACT Phase-4 formula, not reimplemented.
        total = .5 * balanced + .5 * dice
        if any(not torch.isfinite(v).all() for v in (balanced, ce_bg, dice, total)):
            raise ValueError('Nonfinite loss; update forbidden')
        return dict(total=total, cross_entropy=balanced, ce_balanced=balanced,
                    ce_foreground=ce_fg, ce_background=ce_bg, foreground_dice_loss=dice,
                    active_foreground_classes=original['active_foreground_classes'])

    def forward(self, logits, target, valid_pixels):
        return self.components(logits, target, valid_pixels)['total']


def bn_snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()
            if 'running_' in k or 'num_batches_tracked' in k}


def assert_bn(model, frozen):
    current = model.state_dict()
    if any(not torch.equal(current[k], v) for k, v in frozen.items()):
        raise ValueError('Frozen BN running statistics changed; update forbidden')
    if any(m.training for m in model.encoder.modules() if isinstance(m, nn.BatchNorm2d)):
        raise ValueError('Encoder BatchNorm must remain eval')


def check_optimizer(model, optimizer):
    _check_optimizer(model, optimizer)
    for group, lr in zip(optimizer.param_groups, (3e-5, 3e-4)):
        if group['lr'] != lr or group['weight_decay'] != .01:
            raise ValueError('Exact Phase6 AdamW/LRs/weight decay required')


def epoch_balanced(model, loader, *, device, epoch, optimizer=None, criterion=None,
                   max_batches=None, progress=None, capture=None, frozen_bn=None):
    training = optimizer is not None
    partition = 'train' if training else 'validation'
    check_loader(loader, partition); assert_mvp(model)
    if type(epoch) is not int or not 0 <= epoch <= 100 or (training and epoch == 0):
        raise ValueError('Bounded epoch required')
    if training and capture is not None:
        raise ValueError('Capture validation only')
    criterion = BalancedCELoss() if criterion is None else criterion
    if type(criterion) is not BalancedCELoss or type(criterion.original) is not MockMaskedLoss:
        raise ValueError('Exact isolated balanced CE with unchanged Dice required')
    if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
        raise ValueError('Positive software smoke limit required')
    if loader.generator is None or loader.generator.initial_seed() != 42 + (epoch if training else 0):
        raise ValueError('Deterministic loader must follow set_epoch')
    if training: check_optimizer(model, optimizer)
    loader.dataset.set_epoch(epoch if training else 0)
    previous = model.training
    before = state_digest(model) if not training else None
    before_grad = state_digest(model, gradients=True) if not training else None
    frozen_bn = bn_snapshot(model) if frozen_bn is None else frozen_bn
    model.train(training)
    losses, order, good = [], [], []
    metrics = MockMaskedMetrics(); steps = gradient_count = 0
    probability_sums = {c: [0., 0., 0] for c in (1, 3)}
    try:
        assert_bn(model, frozen_bn)
        batches = iter(loader) if max_batches is None else islice(loader, max_batches)
        with torch.enable_grad() if training else torch.no_grad():
            for index, raw in enumerate(batches):
                if training: optimizer.zero_grad(set_to_none=True)
                logits, batch = forward_mvp(model, raw, loader.dataset, device)
                assert_bn(model, frozen_bn)  # Includes forward hooks/mutations, BEFORE backward/update.
                parts = criterion.components(logits, batch.mask, batch.valid_pixels)
                loss = parts['total']
                if (loss.ndim != 0 or not torch.isfinite(loss)
                        or not torch.equal(loss, .5*parts['ce_balanced']+.5*parts['foreground_dice_loss'])):
                    raise ValueError('Invalid/changed/nonfinite total loss')
                if training:
                    loss.backward(); gradient_count = check_finite_gradients(model)
                    loader.dataset.source.check_sample(raw['sample_id'][0], partition)
                    assert_bn(model, frozen_bn); check_optimizer(model, optimizer)
                    optimizer.step(); check_optimizer(model, optimizer); steps += 1
                elif torch.is_grad_enabled() or logits.requires_grad:
                    raise ValueError('Validation must be eval/no_grad')
                metrics.update(logits, batch.mask, batch.valid_pixels)
                losses.append({k: None if parts[k] is None else float(parts[k].detach()) for k in (
                    'total', 'cross_entropy', 'ce_balanced', 'ce_foreground', 'ce_background', 'foreground_dice_loss')})
                order.append(raw['sample_id'][0])
                if not training:
                    probabilities = logits.detach().softmax(1)
                    for c in probability_sums:
                        selected = batch.valid_pixels & (batch.mask == c)
                        n = int(selected.sum())
                        if n:
                            probability_sums[c][0] += float(probabilities[:, c][selected].double().sum())
                            probability_sums[c][1] += float(probabilities[:, 0][selected].double().sum())
                            probability_sums[c][2] += n
                if capture is not None: capture(raw, batch, logits)
                if bool(raw['is_good'][0]):
                    pred = logits.detach().argmax(1)[batch.valid_pixels]
                    histogram = torch.bincount(pred, minlength=9).cpu().tolist()
                    n = len(pred); fg = n-histogram[0]
                    dominant = 1+int(np.argmax(histogram[1:])) if fg else None
                    good.append(dict(sample_id=order[-1], valid_pixels=n, predicted_foreground_pixels=fg,
                        predicted_foreground_fraction=fg/n, dominant_false_foreground_class_id=dominant,
                        dominant_false_foreground_class=CLASSES[dominant] if dominant else None,
                        predicted_class_histogram=histogram))
                if progress is not None and (index+1) % 32 == 0: progress(index+1)
        expected = {s.sample_id for s, _ in loader.dataset.records}
        if not order or len(order) != len(set(order)) or (max_batches is None and set(order) != expected):
            raise ValueError('Incomplete/duplicate/wrong partition epoch')
        assert_bn(model, frozen_bn)
        if not training and (state_digest(model) != before or state_digest(model, gradients=True) != before_grad):
            raise ValueError('Validation mutated state/gradients')
        result_metrics = augment_metrics(metrics.compute())
        matrix = np.asarray(result_metrics['confusion_matrix'])
        rare = {}
        for c, (correct, background, count) in probability_sums.items():
            row = result_metrics['per_class'][CLASSES[c]]
            tp = int(matrix[c, c])
            rare[CLASSES[c]] = dict(class_id=c, support=row['support'], predicted_pixels=row['predicted_pixels'],
                tp=tp, fp=row['predicted_pixels']-tp, fn=row['support']-tp, recall=row['recall'], dice=row['dice'],
                mean_gt_probability_correct_class=correct/count if count else None,
                mean_background_probability_on_gt=background/count if count else None,
                probability_support=count, probability_scope='VALIDATION GT valid pixels only' if not training else 'not collected for online TRAIN')
        averaged = {}
        for key in losses[0]:
            values = [x[key] for x in losses if x[key] is not None]
            averaged[key] = sum(values)/len(values) if values else None
        return dict(partition=partition, epoch=epoch, samples=len(order), sample_order=order,
            losses=averaged, diagnostic_ce_foreground_images=sum(x['ce_foreground'] is not None for x in losses),
            diagnostic_ce_policy='CE_foreground: mean over NG images only/null if none; CE_background: mean over all images; total/CE_balanced/Dice: image means',
            metrics=result_metrics, rare_class_diagnostics=rare, good_images=good_statistics(good),
            optimizer_steps=steps, finite_gradient_parameter_tensors=gradient_count, fp32=True,
            normalization_count=1, frozen_bn_verified_before_each_update=True, validation_no_grad_verified=not training,
            metric_state='online augmented pre-update TRAIN' if training else 'fixed-weight unaugmented VALIDATION',
            software_smoke_only=max_batches is not None, **FLAGS)
    finally:
        if training: optimizer.zero_grad(set_to_none=True)
        model.train(previous)


def checkpoint_metadata(epoch, validation, kind, version):
    metadata = phase6_metadata(epoch, validation, kind, version)
    metadata.update(schema='MOCK_PHASE8_BALANCED_CE_V1', candidate_type='POST_TEST_MOCK_RESEARCH_ONLY',
                    loss='0.5 FG/BG balanced CE + 0.5 exact Phase4 GT-present foreground Dice', **FLAGS)
    return metadata


def _check_metadata(meta, kind, version):
    if (meta.get('schema') != 'MOCK_PHASE8_BALANCED_CE_V1'
        or any(meta.get(k) != v for k, v in FLAGS.items())
        or meta.get('architecture_version') != ARCHITECTURE or meta.get('taxonomy') != list(CLASSES)
        or meta.get('manifest_sha256') != MANIFEST_SHA or meta.get('split_sha256') != SPLIT_SHA
        or meta.get('kind') != kind or meta.get('run_version') != version):
        raise ValueError('Scoped post-test MOCK-only checkpoint required')
    expected = checkpoint_metadata(meta['epoch'], meta['validation_metrics'], kind, version)
    if meta != expected: raise ValueError('Checkpoint provenance changed')


def save_checkpoint(path, model, metadata):
    path = Path(path); assert_mvp(model)
    _check_metadata(metadata, metadata.get('kind'), path.parent.name)
    if (path.parent.parent.name != 'mock_phase_8' or path.name != metadata['kind']+'_checkpoint.pt'
            or any(p.exists() and is_link(p) for p in (path, *path.parents))):
        raise ValueError('Only new scoped Phase8 checkpoint destinations allowed')
    if path.exists() and metadata['kind'] != 'best': raise FileExistsError(path)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if any(not torch.isfinite(v).all() for v in state.values()): raise ValueError('Nonfinite checkpoint')
    atomic_write(path, lambda stream: torch.save(dict(metadata=metadata, model_state=state), stream))


def load_checkpoint(path, model, *, kind):
    path = Path(path)
    if path.parent.parent.name != 'mock_phase_8' or path.name != kind+'_checkpoint.pt':
        raise ValueError('Only Phase8 checkpoint for verification; Phase6/7 initialization forbidden')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    _check_metadata(payload['metadata'], kind, path.parent.name)
    model.load_state_dict(payload['model_state'], strict=True); assert_mvp(model)
    return payload['metadata']

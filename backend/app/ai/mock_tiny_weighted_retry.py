"""Phase 5B: fixed TRAIN-derived CE weights, no other training change.

Old Phase 5/5A unweighted guards remain unchanged. This module reuses the
approved Phase 4 step and Dice implementation. No held-out partition access.
"""

import math

import torch
from torch.utils.data import DataLoader

from backend.app.ai.mock_segmentation_dataset import make_mock_dataloader
from backend.app.ai.mock_tiny_diagnostics import diagnose_logits
from backend.app.ai.mock_tiny_overfit import assert_tiny_dataset
from backend.app.ai.mock_training_loop import (
    MockMaskedLoss, MockMaskedMetrics, _check_model, _forward, train_one_epoch,
)


APPROVED_WEIGHTS = (
    0.01729969623427854, 1.8744360125837394, 0.6342052266370052,
    2.030285582420303, 1.1104014672660407, 0.9680444823002233,
    0.8005810330083503, 0.8780640453205766, 0.6866824542294838,
)
WEIGHT_SOURCE = 'train_only_prevalence.candidate_schemes_not_enabled.inverse_sqrt_frequency_mean_normalized'
CLASSIFICATION_RULE = (
    'Predeclared descriptive comparison, not new pass criteria: HELPED requires '
    'strictly higher macro hard Dice AND IoU, neither target confusion count '
    'increasing, and Good FP guard passing. HELPED AND PASSED additionally requires '
    'the unchanged three-epoch gate. HURT means both macro metrics strictly lower '
    'or Good FP guard failing. Other tradeoffs or a software failure are INCONCLUSIVE.'
)


def verify_weight_source(report):
    value = report
    for key in WEIGHT_SOURCE.split('.'):
        value = value[key]
    if tuple(value) != APPROVED_WEIGHTS:
        raise ValueError('Approved Phase 4 TRAIN-only weight provenance mismatch')
    return APPROVED_WEIGHTS


class WeightedTinyLoss(MockMaskedLoss):
    """Fixed weights affect CE only; Dice and 0.5/0.5 outer ratio unchanged."""
    def __init__(self):
        super().__init__(class_weights=APPROVED_WEIGHTS)
        self.rows = []

    def assert_weights(self):
        expected = torch.tensor(APPROVED_WEIGHTS, dtype=torch.float32, device=self.class_weights.device) if self.class_weights is not None else None
        if expected is None or self.class_weights.dtype != torch.float32 or not torch.equal(self.class_weights, expected):
            raise ValueError('Only exact preapproved Phase 4 weights allowed')

    def components(self, logits, target, valid_pixels):
        self.assert_weights()
        return super().components(logits, target, valid_pixels)

    def forward(self, logits, target, valid_pixels):
        parts = self.components(logits, target, valid_pixels)
        self.rows.append({key: float(parts[key].detach()) for key in ('total', 'cross_entropy', 'foreground_dice_loss')})
        return parts['total']


def train_weighted_tiny_epoch(model, dataset, criterion, optimizer, *, device, epoch):
    assert_tiny_dataset(dataset)
    if not isinstance(criterion, WeightedTinyLoss):
        raise ValueError('Fixed weighted loss required for Phase 5B')
    criterion.assert_weights()
    dataset.set_epoch(epoch)
    criterion.rows.clear()
    result = train_one_epoch(model, make_mock_dataloader(dataset, batch_size=1), criterion, optimizer, device=device)
    if result['batches'] != 4 or result['optimizer_steps'] != 4 or len(criterion.rows) != 4:
        raise ValueError('Exactly four TRAIN samples and four steps required')
    result['cross_entropy'] = sum(row['cross_entropy'] for row in criterion.rows) / 4
    result['foreground_dice_loss'] = sum(row['foreground_dice_loss'] for row in criterion.rows) / 4
    return result


@torch.no_grad()
def diagnose_weighted(logits, target, valid, class_id, criterion):
    # Reuse only observational probabilities/confusions. Replace ALL unweighted
    # loss fields so no Phase 5A unweighted objective is mislabeled as weighted.
    result = diagnose_logits(logits, target, valid, class_id)
    parts = criterion.components(logits, target, valid)
    result.update(total_loss=float(parts['total']), ce_loss=float(parts['cross_entropy']),
        foreground_dice_loss=float(parts['foreground_dice_loss']),
        weighted_ce_contribution=0.5 * float(parts['cross_entropy']),
        weighted_dice_contribution=0.5 * float(parts['foreground_dice_loss']),
        ce_class_weighted=True)
    inside = result['mean_probability_inside_gt']['correct_class']
    outside = result['mean_probability_outside_gt']['gt_class']
    result['probability_enrichment_inside_over_outside'] = inside / outside if inside is not None and outside else None
    return result


@torch.no_grad()
def evaluate_weighted_tiny(model, dataset, *, device, epoch):
    """Same fixed in-sample TRAIN evaluation; weighted loss, identical hard metrics."""
    assert_tiny_dataset(dataset)
    _check_model(model)
    if torch.is_autocast_enabled() or torch.is_autocast_enabled('cpu'):
        raise ValueError('AMP forbidden')
    previous = model.training
    criterion, metrics = WeightedTinyLoss().to(device), MockMaskedMetrics()
    losses, per_image, diagnostics, visuals = [], [], [], []
    try:
        model.eval()
        for raw in DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0):
            logits, batch = _forward(model, raw, dataset.source.split_sha256, torch.device(device))
            parts = criterion.components(logits, batch.mask, batch.valid_pixels)
            losses.append({k: float(parts[k]) for k in ('total', 'cross_entropy', 'foreground_dice_loss')})
            metrics.update(logits, batch.mask, batch.valid_pixels)
            diagnostic = diagnose_weighted(logits, batch.mask, batch.valid_pixels, int(raw['class_id'][0]), criterion)
            diagnostic.update(epoch=epoch, sample_id=batch.sample_ids[0], fabric_id=raw['fabric_id'][0])
            diagnostics.append(diagnostic)
            predicted = diagnostic['predicted_foreground_pixels']
            per_image.append({'sample_id': batch.sample_ids[0], 'fabric_id': raw['fabric_id'][0],
                'class_id': int(raw['class_id'][0]), 'is_good': bool(raw['is_good'][0]),
                'valid_pixels': int(batch.valid_pixels.sum()),
                'foreground_target_pixels': diagnostic['gt_foreground_pixels'],
                'predicted_foreground_pixels': predicted,
                'predicted_foreground_fraction': predicted / int(batch.valid_pixels.sum()),
                'foreground_mean_dice': diagnostic['hard_foreground_dice'],
                'foreground_mean_iou': diagnostic['hard_foreground_iou']})
            # Tiny derived visual tensors only, no weights/checkpoints persisted.
            visuals.append({'sample_id': batch.sample_ids[0], 'image': batch.image[0].cpu(),
                'target': batch.mask[0].cpu(), 'prediction': logits.argmax(1)[0].cpu(), 'valid': batch.valid_pixels[0].cpu()})
        if len(losses) != 4:
            raise ValueError('Exactly four TRAIN evaluations required')
        summary = {k: sum(row[k] for row in losses) / 4 for k in losses[0]}
        summary.update(metrics=metrics.compute(), per_image=per_image)
        return summary, diagnostics, visuals
    finally:
        model.train(previous)


def comparison_values(summary):
    metrics = summary['metrics']
    classes = list(metrics['per_class'].values())
    confusion = metrics['confusion_matrix']
    result = {'foreground_dice': metrics['mean_dice'], 'foreground_iou': metrics['mean_iou'],
        'yarn_to_crease_pixels': confusion[1][2], 'foreign_to_background_pixels': confusion[3][0],
        'good_foreground_fraction': next(r['predicted_foreground_fraction'] for r in summary['per_image'] if r['is_good'])}
    for c in (1, 2, 3):
        result[f'class{c}_dice'] = classes[c]['dice']
        result[f'class{c}_recall'] = classes[c]['recall']
    return result


def classify_comparison(original, weighted, *, succeeded, failure=None):
    if failure:
        return 'INCONCLUSIVE'
    a, b = comparison_values(original), comparison_values(weighted)
    if any(v is None or not math.isfinite(v) for v in (*a.values(), *b.values())):
        return 'INCONCLUSIVE'
    dice_gain = b['foreground_dice'] > a['foreground_dice']
    iou_gain = b['foreground_iou'] > a['foreground_iou']
    safe_good = b['good_foreground_fraction'] <= 0.002
    confusion_not_worse = (b['yarn_to_crease_pixels'] <= a['yarn_to_crease_pixels']
        and b['foreign_to_background_pixels'] <= a['foreign_to_background_pixels'])
    if dice_gain and iou_gain and safe_good and confusion_not_worse:
        return 'WEIGHTING HELPED AND OVERFIT PASSED' if succeeded else 'WEIGHTING HELPED BUT OVERFIT STILL FAILED'
    if not safe_good or (b['foreground_dice'] < a['foreground_dice'] and b['foreground_iou'] < a['foreground_iou']):
        return 'WEIGHTING HURT'
    return 'INCONCLUSIVE'

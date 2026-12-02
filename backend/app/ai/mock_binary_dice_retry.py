"""Phase 5E ONLY: change the outer CE/Dice ratio; never a release candidate.

The two loops intentionally mirror immutable Phase 5C. Its exact-type loss guard
is NOT relaxed. Model, remap, sampler, optimizer, metrics and gate are reused.
"""
import torch
from torch.utils.data import DataLoader

from backend.app.ai.mock_binary_diagnostic import (
    BinaryMaskedLoss, BinaryMetrics, assert_binary_dataset, assert_binary_model,
    check_binary_optimizer, forward_binary, binary_scores,
)
from backend.app.ai.mock_segmentation_dataset import make_mock_dataloader
from backend.app.ai.mock_training_loop import check_finite_gradients

PASSED = 'A. DICE-HEAVIER OBJECTIVE PASSED OVERFIT GATE'
IMPROVED = 'B. DICE-HEAVIER OBJECTIVE IMPROVED SPATIAL QUALITY BUT GATE STILL FAILED'
HURT = 'C. DICE-HEAVIER OBJECTIVE HURT'
INCONCLUSIVE = 'D. INCONCLUSIVE'
CLASSIFICATION_RULE = (
    'Predeclared descriptive comparison at final raw-logit argmax only. '
    'A: original three-consecutive-epoch gate passed. Otherwise C: Good FP '
    'guard exceeded, or both pooled Dice/IoU do not improve and at least one '
    'decreases. Otherwise B: both pooled Dice/IoU strictly improve, no NG Dice '
    'decreases and at least one NG Dice strictly improves, with Good guard met. '
    'Otherwise D (mixed/no hard improvement or incomplete evidence). '
    'These are diagnostic interpretation rules, NOT production acceptance criteria.'
)


class DiceHeavyLoss(BinaryMaskedLoss):
    """Only the outer ratio changes; identical unweighted valid-region terms."""
    def components(self, logits, target, valid):
        parts = super().components(logits, target, valid)
        parts['total'] = 0.25 * parts['cross_entropy'] + 0.75 * parts['foreground_dice_loss']
        if not torch.isfinite(parts['total']):
            raise ValueError('Nonfinite Dice-heavy loss; optimizer step forbidden')
        return parts


def classify_retry(baseline, final, *, succeeded, failure=None):
    if failure:
        return INCONCLUSIVE
    if succeeded:
        return PASSED
    good = [r for r in final['per_image'] if r['is_good']]
    if len(good) != 1:
        return INCONCLUSIVE
    keys = ('foreground_dice', 'foreground_iou')
    pairs = [(baseline['metrics'][k], final['metrics'][k]) for k in keys]
    if any(a is None or b is None for a, b in pairs):
        return INCONCLUSIVE
    import math
    if not all(math.isfinite(x) for pair in pairs for x in pair):
        return INCONCLUSIVE
    fraction = good[0]['predicted_foreground_fraction']
    if not math.isfinite(fraction):
        return INCONCLUSIVE
    if fraction > 0.002 or (all(b <= a for a, b in pairs) and any(b < a for a, b in pairs)):
        return HURT
    old = {r['sample_id']: r for r in baseline['per_image'] if not r['is_good']}
    new = {r['sample_id']: r for r in final['per_image'] if not r['is_good']}
    if len(old) != 3 or old.keys() != new.keys():
        return INCONCLUSIVE
    dice = [(old[k]['dice'], new[k]['dice']) for k in old]
    if any(a is None or b is None or not math.isfinite(a) or not math.isfinite(b) for a, b in dice):
        return INCONCLUSIVE
    if all(b > a for a, b in pairs) and all(b >= a for a, b in dice) and any(b > a for a, b in dice):
        return IMPROVED
    return INCONCLUSIVE


def train_dice_heavy_epoch(model, dataset, criterion, optimizer, *, device, epoch):
    assert_binary_dataset(dataset)
    assert_binary_model(model)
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
                logits, batch, target = forward_binary(model, raw, dataset.source.split_sha256, device)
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
def evaluate_dice_heavy_tiny(model, dataset, *, device, epoch, capture_maps=False):
    assert_binary_dataset(dataset)
    assert_binary_model(model)
    previous, criterion, metrics = model.training, DiceHeavyLoss(), BinaryMetrics()
    losses, rows, maps = [], [], []
    try:
        model.eval()
        for raw in DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0):
            logits, batch, target = forward_binary(model, raw, dataset.source.split_sha256, device)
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



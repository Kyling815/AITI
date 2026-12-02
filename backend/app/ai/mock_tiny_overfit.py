"""Phase 5 controlled TRAIN-only memorization, not model-quality evidence.

Reuses approved Phase 2 dataset, Phase 3 model and Phase 4 loss/optimizer/step.
No checkpoint, registry integration, class weighting, AMP or scheduler.
"""

from dataclasses import asdict, dataclass
import math

import torch
from torch.utils.data import DataLoader

from backend.app.ai.mock_segmentation_dataset import MockSegmentationDataset, make_mock_dataloader
from backend.app.ai.mock_training_loop import MockMaskedLoss, MockMaskedMetrics, _check_model, _forward, train_one_epoch
from backend.app.core.mock_segmentation_data import MockPreprocessingConfig
from backend.app.services.mock_dataset_audit import CLASSES


@dataclass(frozen=True)
class TinyOverfitConfig:
    max_epochs: int = 100
    loss_relative_reduction: float = 0.65
    minimum_foreground_dice: float = 0.85
    minimum_dice_gain: float = 0.50
    minimum_foreground_iou: float = 0.75
    minimum_ng_sample_dice: float = 0.75
    minimum_present_class_dice: float = 0.75
    maximum_good_foreground_fraction: float = 0.002
    consecutive_epochs: int = 3

    def __post_init__(self):
        if type(self.max_epochs) is not int or not 1 <= self.max_epochs <= 100:
            raise ValueError('Bounded max_epochs 1..100 required')
        if type(self.consecutive_epochs) is not int or not 1 <= self.consecutive_epochs <= 100:
            raise ValueError('Bounded consecutive epoch count required')
        for key, value in asdict(self).items():
            if key not in ('max_epochs', 'consecutive_epochs') and (type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError('Finite software sanity fractions in [0,1] required')


def select_tiny_samples(source):
    """Lexical sample IDs, ascending class IDs, alternate preferred fabric.

    Uses TRAIN metadata only; never ranks mask size or model performance.
    """
    records = sorted((r for r in source.records if r[0].split == 'train'), key=lambda r: r[0].sample_id)
    good = [r for r in records if r[0].label == 'normal']
    class_names = [name for name in CLASSES[1:] if any(r[0].binary_class_name == name for r in records)]
    fabrics = sorted({r[0].fabric_id for r in records})
    if not good or len(class_names) < 3 or not fabrics:
        raise ValueError('Need TRAIN Good + three distinct foreground classes')
    chosen = [good[0]]
    for i, name in enumerate(class_names[:3]):
        candidates = [r for r in records if r[0].binary_class_name == name]
        preferred = [r for r in candidates if r[0].fabric_id == fabrics[i % len(fabrics)]]
        chosen.append((preferred or candidates)[0])
    return tuple(r[0].sample_id for r in chosen)


class TinyTrainDataset(MockSegmentationDataset):
    def __init__(self, source, sample_ids):
        super().__init__(source, partition='train', config=MockPreprocessingConfig(train_augmentation=False))
        if len(sample_ids) != 4 or len(set(sample_ids)) != 4:
            raise ValueError('Exactly four unique TRAIN sample IDs required')
        lookup = {r[0].sample_id: r for r in self.records}
        if any(sample_id not in lookup for sample_id in sample_ids):
            raise ValueError('Unknown or non-TRAIN tiny member forbidden')
        self.records = tuple(lookup[sample_id] for sample_id in sample_ids)
        good = sum(r[0].label == 'normal' for r in self.records)
        foreground = {r[0].binary_class_name for r in self.records if r[0].label != 'normal'}
        if good != 1 or len(foreground) != 3:
            raise ValueError('Tiny set requires one Good and three distinct defect classes')
        self.sample_ids = tuple(sample_ids)


def assert_tiny_dataset(dataset):
    if (not isinstance(dataset, TinyTrainDataset) or dataset.partition != 'train'
            or dataset.config.image_size != 256 or dataset.config.train_augmentation
            or tuple(r[0].sample_id for r in dataset.records) != dataset.sample_ids
            or any(r[0].split != 'train' for r in dataset.records)):
        raise ValueError('Fixed unaugmented TRAIN-only tiny set required')


class LoggedTinyLoss(MockMaskedLoss):
    """Exact approved Phase 4 loss, detached scalar logging only."""
    def __init__(self):
        super().__init__(class_weights=None)
        self.rows = []

    def forward(self, logits, target, valid_pixels):
        if self.class_weights is not None:
            raise ValueError('No class weighting in Phase 5')
        parts = self.components(logits, target, valid_pixels)
        self.rows.append({key: float(parts[key].detach()) for key in ('total', 'cross_entropy', 'foreground_dice_loss')})
        return parts['total']


def train_tiny_epoch(model, dataset, criterion, optimizer, *, device, epoch):
    assert_tiny_dataset(dataset)
    if not isinstance(criterion, LoggedTinyLoss) or criterion.class_weights is not None:
        raise ValueError('Unweighted approved loss with scalar logging required')
    dataset.set_epoch(epoch)
    criterion.rows.clear()
    result = train_one_epoch(model, make_mock_dataloader(dataset, batch_size=1), criterion, optimizer, device=device)
    if result['batches'] != 4 or len(criterion.rows) != 4 or result['optimizer_steps'] != 4:
        raise ValueError('Tiny epoch must visit exactly four samples once')
    result['cross_entropy'] = sum(r['cross_entropy'] for r in criterion.rows) / 4
    result['foreground_dice_loss'] = sum(r['foreground_dice_loss'] for r in criterion.rows) / 4
    return result


@torch.no_grad()
def evaluate_tiny_train(model, dataset, *, device, include_predictions=False):
    """In-sample TRAIN measurement only, not validate_one_epoch/held-out scoring."""
    assert_tiny_dataset(dataset)
    _check_model(model)
    if torch.is_autocast_enabled() or torch.is_autocast_enabled('cpu'):
        raise ValueError('AMP forbidden')
    previous = model.training
    criterion, metrics, rows, per_image, visuals = MockMaskedLoss().to(device), MockMaskedMetrics(), [], [], []
    try:
        model.eval()
        for raw in DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0):
            logits, batch = _forward(model, raw, dataset.source.split_sha256, torch.device(device))
            parts = criterion.components(logits, batch.mask, batch.valid_pixels)
            rows.append({k: float(parts[k]) for k in ('total', 'cross_entropy', 'foreground_dice_loss')})
            metrics.update(logits, batch.mask, batch.valid_pixels)
            individual = MockMaskedMetrics()
            individual.update(logits, batch.mask, batch.valid_pixels)
            computed = individual.compute()
            prediction = logits.argmax(1)
            pred_foreground = int(((prediction != 0) & batch.valid_pixels).sum())
            is_good = bool(raw['is_good'][0])
            per_image.append({'sample_id': batch.sample_ids[0], 'fabric_id': raw['fabric_id'][0],
                'class_id': int(raw['class_id'][0]), 'is_good': is_good,
                'valid_pixels': int(batch.valid_pixels.sum()),
                'foreground_target_pixels': int(((batch.mask != 0) & batch.valid_pixels).sum()),
                'predicted_foreground_pixels': pred_foreground,
                'predicted_foreground_fraction': pred_foreground / int(batch.valid_pixels.sum()),
                'foreground_mean_dice': computed['mean_dice'], 'foreground_mean_iou': computed['mean_iou']})
            if include_predictions:
                visuals.append({'sample_id': batch.sample_ids[0], 'image': batch.image[0].cpu(),
                    'target': batch.mask[0].cpu(), 'prediction': prediction[0].cpu(), 'valid': batch.valid_pixels[0].cpu()})
        if len(rows) != 4:
            raise ValueError('Tiny evaluation must visit four TRAIN samples')
        result = {key: sum(row[key] for row in rows) / 4 for key in rows[0]}
        result.update(metrics=metrics.compute(), per_image=per_image)
        return result, visuals
    finally:
        model.train(previous)


def overfit_checks(initial, current, config):
    base_loss, loss = initial['total'], current['total']
    baseline_dice = initial['metrics']['mean_dice']
    dice, iou = current['metrics']['mean_dice'], current['metrics']['mean_iou']
    if base_loss <= 0 or not math.isfinite(base_loss):
        raise ValueError('Positive finite initial loss required')
    finite = all(v is not None and math.isfinite(v) for v in (loss, baseline_dice, dice, iou))
    if not finite:
        return {'finite_metrics': False, 'all_met': False}
    reduction = 1 - loss / base_loss
    present_names = [name for name, value in current['metrics']['per_class'].items()
                     if name != 'background' and value['target_pixels'] > 0]
    ng = [r for r in current['per_image'] if not r['is_good']]
    good = [r for r in current['per_image'] if r['is_good']]
    checks = {'finite_metrics': True, 'loss_relative_reduction': reduction >= config.loss_relative_reduction,
        'foreground_dice': dice >= config.minimum_foreground_dice,
        'dice_gain': dice - baseline_dice >= config.minimum_dice_gain,
        'foreground_iou': iou >= config.minimum_foreground_iou,
        'each_ng_sample_dice': len(ng) == 3 and all(r['foreground_mean_dice'] is not None and
            r['foreground_mean_dice'] >= config.minimum_ng_sample_dice for r in ng),
        'each_present_class_dice': len(present_names) == 3 and all(current['metrics']['per_class'][name]['dice'] is not None and
            current['metrics']['per_class'][name]['dice'] >= config.minimum_present_class_dice for name in present_names),
        'good_foreground_fraction': len(good) == 1 and good[0]['predicted_foreground_fraction'] <= config.maximum_good_foreground_fraction}
    checks['all_met'] = all(checks.values())
    checks['observed_loss_relative_reduction'] = reduction
    checks['observed_dice_gain'] = dice - baseline_dice
    return checks


def config_document(config):
    return {'scope': 'SOFTWARE / TINY TRAIN MEMORIZATION ONLY — NOT PRODUCTION THRESHOLDS',
        'criteria_declared_before_training': asdict(config), 'input_size': 256, 'batch_size': 1,
        'precision': 'FP32', 'encoder_lr': 3e-5, 'decoder_lr': 3e-4, 'weight_decay': 0.01,
        'class_weights': None, 'augmentation': False, 'amp': False, 'fp16': False,
        'scheduler': None, 'focal_loss': False, 'checkpoint_saved': False}

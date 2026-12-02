"""Offline MOCK Phase 4 infrastructure. No candidate/checkpoint/registry writes.

FP32 only. The approved model normalizes raw RGB exactly once internally.
Loss Dice averages GT-present foreground classes only; CE handles false positives
including Good-only batches. Hard metrics include false-positive-only classes as
zero Dice/IoU/F1, and absent-in-both classes as null (never perfect).
"""

from dataclasses import dataclass, replace
from itertools import islice
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from backend.app.ai.mock_model_baseline import _seal_loader_batch, validate_baseline_batch
from backend.app.ai.mock_segmentation_dataset import MockSegmentationDataset, make_mock_dataloader
from backend.app.ai.segmentation_metrics import SegmentationMetrics
from backend.app.ai.segmentation_model import ResNet18UNet
from backend.app.core.mock_segmentation_data import MockPreprocessingConfig
from backend.app.services.mock_dataset_audit import CLASSES


def _masked_scores(logits, target, valid_pixels):
    if (logits.ndim != 4 or logits.shape[1] != 9 or logits.dtype != torch.float32
            or not torch.isfinite(logits).all()):
        raise ValueError('Finite FP32 raw [B,9,H,W] logits required')
    if (target.shape != (logits.shape[0], *logits.shape[2:]) or target.dtype != torch.int64
            or valid_pixels.shape != target.shape or valid_pixels.dtype != torch.bool
            or target.device != logits.device or valid_pixels.device != logits.device or not valid_pixels.any()):
        raise ValueError('Matching int64 target and nonempty boolean valid_pixels required')
    selected_target = target[valid_pixels]
    if torch.any((selected_target < 0) | (selected_target > 8)):
        raise ValueError('Valid-region class IDs must be 0..8')
    return logits.permute(0, 2, 3, 1)[valid_pixels], selected_target


class MockMaskedLoss(nn.Module):
    """0.5 CE + 0.5 GT-present foreground soft Dice; no default weighting.

    Empty foreground: Dice term is graph-connected zero, not Dice score=1.
    Optional explicit weights affect CE only. Their provenance must be train-only.
    """

    def __init__(self, class_weights=None):
        super().__init__()
        weights = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32).clone()
        if weights is not None and (weights.shape != (9,) or not torch.isfinite(weights).all() or torch.any(weights <= 0)):
            raise ValueError('Nine finite positive explicit CE class weights required')
        self.register_buffer('class_weights', weights)

    def components(self, logits, target, valid_pixels):
        scores, labels = _masked_scores(logits, target, valid_pixels)
        ce = F.cross_entropy(scores, labels, weight=self.class_weights)
        probabilities = scores.softmax(1)
        one_hot = F.one_hot(labels, 9).to(scores.dtype)
        present = one_hot.sum(0) > 0
        present[0] = False
        active = int(present.sum())
        if active:
            intersection = (probabilities * one_hot).sum(0)
            denominator = probabilities.sum(0) + one_hot.sum(0)
            dice = 1 - (2 * intersection[present] / denominator[present]).mean()
        else:
            dice = scores.sum() * 0
        total = 0.5 * ce + 0.5 * dice
        if not all(torch.isfinite(value).all() for value in (ce, dice, total)):
            raise ValueError('Nonfinite loss; optimizer step forbidden')
        return {'total': total, 'cross_entropy': ce, 'foreground_dice_loss': dice,
                'active_foreground_classes': active}

    def forward(self, logits, target, valid_pixels):
        return self.components(logits, target, valid_pixels)['total']


class MockMaskedMetrics:
    """Reuse legacy confusion implementation AFTER filtering valid pixels."""

    def __init__(self):
        self.metrics = SegmentationMetrics(CLASSES)

    def update(self, logits, target, valid_pixels):
        scores, labels = _masked_scores(logits.detach(), target, valid_pixels)
        self.metrics.update(scores.argmax(1).cpu().numpy(), labels.cpu().numpy())

    def compute(self):
        result = self.metrics.compute()
        for index, value in enumerate(result['per_class'].values()):
            tp = int(self.metrics.confusion[index, index])
            denominator = value['target_pixels'] + value['predicted_pixels']
            value['f1'] = 2 * tp / denominator if denominator else None
        def average(key):
            values = [value[key] for name, value in result['per_class'].items()
                      if name != 'background' and value[key] is not None]
            return float(np.mean(values)) if values else None
        result.update({name: average(metric) for name, metric in (
            ('macro_recall', 'recall'), ('macro_precision', 'precision'), ('macro_f1', 'f1'),
            ('mean_iou', 'iou'), ('mean_dice', 'dice'))})
        result['macro_scope'] = 'foreground IDs 1..8; skip undefined denominators per metric; background reported separately'
        result['absent_class_policy'] = 'absent in target AND prediction: null; false-positive-only: Dice/IoU/F1=0, recall=null'
        return result


@dataclass(frozen=True)
class MockOptimizerConfig:
    encoder_lr: float = 3e-5
    decoder_lr: float = 3e-4
    weight_decay: float = 0.01

    def __post_init__(self):
        if (not all(math.isfinite(v) for v in (self.encoder_lr, self.decoder_lr, self.weight_decay))
                or self.encoder_lr <= 0 or self.decoder_lr <= 0 or self.weight_decay < 0):
            raise ValueError('Finite positive initial LRs and nonnegative weight decay required')


def build_mock_optimizer(model, config=MockOptimizerConfig()):
    _check_model(model)
    return torch.optim.AdamW([
        {'params': list(model.encoder.parameters()), 'lr': config.encoder_lr, 'name': 'encoder'},
        {'params': list(model.decoder.parameters()) + list(model.head.parameters()),
         'lr': config.decoder_lr, 'name': 'decoder_head'},
    ], weight_decay=config.weight_decay)


def _check_model(model):
    if (not isinstance(model, ResNet18UNet) or model.taxonomy.classes != CLASSES
            or model.head.out_channels != 9 or model.decoder_channels != (128, 64, 32, 16, 16)
            or not model.freeze_encoder_batchnorm or model.encoder_weights_sha256 is None
            or any(p.dtype != torch.float32 for p in model.parameters())):
        raise ValueError('Approved independent pretrained nine-class FP32 architecture required')


def _check_loader(loader, partition):
    if (not isinstance(loader.dataset, MockSegmentationDataset) or loader.dataset.partition != partition
            or loader.dataset.config.image_size != 256 or loader.batch_size != 1 or loader.drop_last):
        raise ValueError(f'Actual {partition} Mock loader, 256x256, batch=1 required; TEST forbidden')


def _forward(model, raw, split_sha256, device):
    batch = _seal_loader_batch(raw, split_sha256)
    batch = replace(batch, image=batch.image.to(device), mask=batch.mask.to(device),
                    valid_pixels=batch.valid_pixels.to(device))
    validate_baseline_batch(batch)
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    if not torch.equal(model.rgb_mean, mean) or not torch.equal(model.rgb_std, std):
        raise ValueError('ImageNet normalization buffers changed')
    expected = (batch.image - mean) / std
    calls = []
    def check_input(module, args):
        calls.append(True)
        if not torch.equal(args[0], expected):
            raise ValueError('Exactly-once ImageNet normalization violated')
    hook = model.encoder.conv1.register_forward_pre_hook(check_input)
    try:
        logits = model(batch.image)
        if logits.shape != (1, 9, 256, 256) or len(calls) != 1:
            raise ValueError('Raw output shape or normalization call count invalid')
        _masked_scores(logits, batch.mask, batch.valid_pixels)
        return logits, batch
    finally:
        hook.remove()


def check_finite_gradients(model):
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters or any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
        raise ValueError('Missing/NaN/Inf gradients; optimizer step forbidden')
    return len(parameters)


def _check_optimizer(model, optimizer):
    if type(optimizer) is not torch.optim.AdamW or len(optimizer.param_groups) != 2:
        raise ValueError('Two-group AdamW required')
    expected = [list(model.encoder.parameters()), list(model.decoder.parameters()) + list(model.head.parameters())]
    for group, parameters, name in zip(optimizer.param_groups, expected, ('encoder', 'decoder_head')):
        if group.get('name') != name or [id(p) for p in group['params']] != [id(p) for p in parameters]:
            raise ValueError('Optimizer must cover independent encoder and decoder/head exactly once')
        if not math.isfinite(group['lr']) or group['lr'] <= 0:
            raise ValueError('Invalid optimizer learning rate')
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('Nonfinite model parameters')
    if any(isinstance(value, torch.Tensor) and not torch.isfinite(value).all()
           for state in optimizer.state.values() for value in state.values()):
        raise ValueError('Nonfinite optimizer state')


def _one_epoch(model, loader, criterion, *, device, optimizer=None, max_batches=None):
    training = optimizer is not None
    _check_model(model)
    _check_loader(loader, 'train' if training else 'validation')
    if not isinstance(criterion, MockMaskedLoss):
        raise ValueError('Masked Mock criterion required')
    if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
        raise ValueError('Positive batch limit required')
    device = torch.device(device)
    if device.type not in ('cpu', 'cuda') or next(model.parameters()).device != device:
        # torch.device('cuda') has no index: accept current CUDA device explicitly.
        if not (device.type == 'cuda' and next(model.parameters()).device == torch.device('cuda', torch.cuda.current_device())):
            raise ValueError('Model/device mismatch')
    if torch.is_autocast_enabled() or torch.is_autocast_enabled('cpu'):
        raise ValueError('AMP disabled in Phase 4')
    if training:
        _check_optimizer(model, optimizer)
    previous = model.training
    metrics, totals, steps, gradient_parameters = MockMaskedMetrics(), [], 0, 0
    try:
        model.train(training)
        batches = iter(loader) if max_batches is None else islice(loader, max_batches)
        with torch.enable_grad() if training else torch.no_grad():
            for raw in batches:
                if training:
                    optimizer.zero_grad(set_to_none=True)
                logits, batch = _forward(model, raw, loader.dataset.source.split_sha256, device)
                loss = criterion(logits, batch.mask, batch.valid_pixels)
                if loss.ndim != 0 or not torch.isfinite(loss):
                    raise ValueError('Nonfinite or nonscalar loss; optimizer step forbidden')
                if training:
                    loss.backward()
                    gradient_parameters = check_finite_gradients(model)
                    optimizer.step()
                    _check_optimizer(model, optimizer)
                    steps += 1
                metrics.update(logits, batch.mask, batch.valid_pixels)
                totals.append(float(loss.detach()))
        if not totals:
            raise ValueError('Empty epoch forbidden')
        return {'loss': sum(totals) / len(totals), 'batches': len(totals), 'optimizer_steps': steps,
                'finite_gradient_parameter_tensors': gradient_parameters, 'metrics': metrics.compute(),
                'batch_size': 1, 'input_shape': [1, 3, 256, 256], 'logits_shape': [1, 9, 256, 256],
                'normalization_count': 1, 'fp32': True, 'amp_enabled': False}
    finally:
        if training:
            optimizer.zero_grad(set_to_none=True)
        model.train(previous)


def train_one_epoch(model, loader, criterion, optimizer, *, device='cpu', max_batches=None):
    """Infrastructure only: callers must NOT launch a full training run in Phase 4."""
    return _one_epoch(model, loader, criterion, device=device, optimizer=optimizer, max_batches=max_batches)


def validate_one_epoch(model, loader, criterion, *, device='cpu', max_batches=None):
    return _one_epoch(model, loader, criterion, device=device, max_batches=max_batches)


def make_training_smoke_loader(source):
    """One known NG TRAIN sample, selected by manifest label, NOT model performance.

    Exercises foreground Dice backward; this is not the full training sampler.
    Dataset/collation/augmentation remain the actual approved Phase 2 pipeline.
    """
    dataset = source.dataset('train')
    index = next(i for i, (sample, _) in enumerate(dataset.records) if sample.label != 'normal')
    return DataLoader(dataset, batch_size=1, sampler=[index], num_workers=0, drop_last=False)


def train_pixel_prevalence(source):
    """TRAIN ONLY; deterministic 256 letterbox BEFORE augmentation. No val/test statistics."""
    dataset = source.dataset('train', MockPreprocessingConfig(train_augmentation=False))
    counts = torch.zeros(9, dtype=torch.int64)
    good, defects = 0, 0
    for batch in make_mock_dataloader(dataset, batch_size=1, num_workers=0):
        counts += torch.bincount(batch['mask'][batch['valid_pixels']], minlength=9)
        good += int(batch['is_good'][0])
        defects += int(not batch['is_good'][0])
    total = int(counts.sum())
    frequencies = counts.double() / total
    present = frequencies > 0
    def normalized_candidate(raw):
        raw = raw / raw[present].mean()
        return [float(raw[i]) if present[i] else None for i in range(9)]
    inverse = torch.where(present, 1 / frequencies.clamp_min(1e-12), 0)
    sqrt_inverse = torch.where(present, frequencies.clamp_min(1e-12).rsqrt(), 0)
    return {'partition': 'train', 'images': len(dataset), 'good_images': good, 'defect_images': defects,
            'image_size': 256, 'augmentation': False, 'policy': 'valid letterbox pixels, before augmentation; padding excluded',
            'valid_pixels': total, 'foreground_pixels': int(counts[1:].sum()),
            'classes': [{'class_id': i, 'name': name, 'valid_pixels': int(counts[i]), 'frequency': float(frequencies[i])}
                        for i, name in enumerate(CLASSES)],
            'class_weighting_enabled': False, 'selected_ce_weights': None,
            'candidate_schemes_not_enabled': {'uniform': [1.0] * 9,
                'inverse_frequency_mean_normalized': normalized_candidate(inverse),
                'inverse_sqrt_frequency_mean_normalized': normalized_candidate(sqrt_inverse)},
            'weighting_caution': 'Inverse frequency can amplify tiny mask noise; inverse sqrt is milder. No weights approved or selected.'}

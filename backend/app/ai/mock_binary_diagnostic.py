"""Isolated Phase 5C binary tiny-TRAIN localization diagnostic, NEVER a candidate.

Uses the unmodified ResNet18UNet implementation with a two-class taxonomy.
Source nine-class labels are sealed first, then remapped in RAM only.
No registry integration, class weights, threshold search, AMP or scheduler.
"""

from dataclasses import dataclass, asdict, replace
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from backend.app.ai.mock_model_baseline import _seal_loader_batch, validate_baseline_batch
from backend.app.ai.mock_segmentation_dataset import make_mock_dataloader
from backend.app.ai.mock_tiny_overfit import assert_tiny_dataset
from backend.app.ai.mock_training_loop import check_finite_gradients
from backend.app.ai.segmentation_model import ResNet18UNet


TINY_IDS = ('fabric_001_01c8405588fe8435ecc0', 'fabric_001_0ca688aa0f42449a856c',
    'fabric_002_0ba5234adee2e8dfdbea', 'fabric_001_53791037d53d03429a13')
PASSED = 'BINARY OVERFIT PASSED — MULTICLASS BOTTLENECK LIKELY'
FAILED = 'BINARY OVERFIT FAILED — DEEPER TRAINING ISSUE'
INCONCLUSIVE = 'INCONCLUSIVE'


@dataclass(frozen=True)
class BinaryTaxonomy:
    classes: tuple[str, str] = ('background', 'defect')


@dataclass(frozen=True)
class BinaryCriteria:
    max_epochs: int = 100
    foreground_dice: float = 0.90
    foreground_iou: float = 0.80
    each_ng_dice: float = 0.85
    maximum_good_foreground_fraction: float = 0.002
    consecutive_epochs: int = 3

    def __post_init__(self):
        # Not a tuning interface; the user predeclared these exact criteria.
        expected = (100, 0.90, 0.80, 0.85, 0.002, 3)
        if tuple(asdict(self).values()) != expected or type(self.max_epochs) is not int or type(self.consecutive_epochs) is not int:
            raise ValueError('Exact user-predeclared Phase 5C criteria required')


class BinaryDiagnosticUNet(ResNet18UNet):
    """Diagnostic-only type; approved nine-class guards must reject this model."""
    diagnostic_only = True
    production_approved = False

    def __init__(self):
        super().__init__(BinaryTaxonomy(), pretrained=True,
            decoder_channels=(128, 64, 32, 16, 16), freeze_encoder_batchnorm=True)


def build_binary_baseline(*, seed=42):
    if type(seed) is not int or seed != 42:
        raise ValueError('Same approved seed 42 required')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = BinaryDiagnosticUNet()
    return model.eval()


def assert_binary_model(model):
    if (type(model) is not BinaryDiagnosticUNet or model.taxonomy != BinaryTaxonomy()
            or model.head.out_channels != 2 or model.decoder_channels != (128, 64, 32, 16, 16)
            or not model.freeze_encoder_batchnorm or model.encoder_weights_sha256 is None
            or any(p.dtype != torch.float32 for p in model.parameters())):
        raise ValueError('Isolated approved two-channel FP32 diagnostic model required')
    if torch.is_autocast_enabled() or torch.is_autocast_enabled('cpu'):
        raise ValueError('AMP forbidden in binary diagnostic')


def assert_binary_dataset(dataset):
    assert_tiny_dataset(dataset)
    if dataset.sample_ids != TINY_IDS:
        raise ValueError('Exact same four approved TRAIN IDs and order required')


def remap_binary(mask):
    if mask.dtype != torch.int64 or mask.ndim != 3 or torch.any((mask < 0) | (mask > 8)):
        raise ValueError('Original int64 0..8 labels required before in-memory remap')
    return (mask > 0).to(torch.int64)  # New tensor: never mutate source or sealed mask.


def binary_scores(logits, target, valid):
    if (logits.ndim != 4 or logits.shape[1] != 2 or logits.dtype != torch.float32
            or not torch.isfinite(logits).all()):
        raise ValueError('Finite FP32 [B,2,H,W] raw logits required')
    if (target.shape != (logits.shape[0], *logits.shape[2:]) or target.dtype != torch.int64
            or valid.shape != target.shape or valid.dtype != torch.bool or not valid.any()
            or target.device != logits.device or valid.device != logits.device):
        raise ValueError('Matching int64 binary target and nonempty boolean valid_pixels required')
    labels = target[valid]
    if torch.any((labels < 0) | (labels > 1)):
        raise ValueError('Binary valid-region labels must be 0 or 1')
    return logits.permute(0, 2, 3, 1)[valid], labels


class BinaryMaskedLoss(nn.Module):
    """0.5 unweighted two-class CE + 0.5 GT-present foreground soft Dice."""
    def components(self, logits, target, valid):
        scores, labels = binary_scores(logits, target, valid)
        ce = F.cross_entropy(scores, labels)  # NO class weighting.
        probabilities = scores.softmax(1)[:, 1]
        foreground = labels == 1
        dice_loss = (1 - 2 * probabilities[foreground].sum() / (probabilities.sum() + foreground.sum())) if foreground.any() else scores.sum() * 0
        total = 0.5 * ce + 0.5 * dice_loss
        if not all(torch.isfinite(value) for value in (ce, dice_loss, total)):
            raise ValueError('Nonfinite binary loss; optimizer step forbidden')
        return {'total': total, 'cross_entropy': ce, 'foreground_dice_loss': dice_loss}

    def forward(self, logits, target, valid):
        return self.components(logits, target, valid)['total']


class BinaryMetrics:
    def __init__(self):
        self.confusion = torch.zeros(2, 2, dtype=torch.int64)

    def update(self, logits, target, valid):
        scores, labels = binary_scores(logits.detach(), target, valid)
        matrix = torch.bincount(labels * 2 + scores.argmax(1), minlength=4).reshape(2, 2).cpu()
        self.confusion += matrix

    def compute(self):
        matrix = self.confusion.tolist()
        per_class = {}
        for c, name in enumerate(('background', 'defect')):
            tp, count, predicted = matrix[c][c], sum(matrix[c]), sum(row[c] for row in matrix)
            per_class[name] = {'target_pixels': count, 'predicted_pixels': predicted,
                'precision': tp / predicted if predicted else None,
                'recall': tp / count if count else None,
                'dice': 2 * tp / (count + predicted) if count + predicted else None,
                'iou': tp / (count + predicted - tp) if count + predicted - tp else None}
        return {'confusion_matrix': matrix, 'valid_pixels': sum(sum(row) for row in matrix),
            'foreground_dice': per_class['defect']['dice'], 'foreground_iou': per_class['defect']['iou'],
            'foreground_recall': per_class['defect']['recall'], 'per_class': per_class,
            'aggregation': 'Pooled binary foreground counts over valid pixels; NOT background average or mean image Dice',
            'absent_policy': 'Absent in GT AND prediction: null, never perfect; FP-only Dice/IoU=0, recall=null'}


def forward_binary(model, raw, split_sha256, device):
    assert_binary_model(model)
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


def build_binary_optimizer(model):
    assert_binary_model(model)
    return torch.optim.AdamW([
        {'params': list(model.encoder.parameters()), 'lr': 3e-5, 'name': 'encoder'},
        {'params': list(model.decoder.parameters()) + list(model.head.parameters()), 'lr': 3e-4, 'name': 'decoder_head'},
    ], weight_decay=0.01)


def check_binary_optimizer(model, optimizer):
    if type(optimizer) is not torch.optim.AdamW or len(optimizer.param_groups) != 2:
        raise ValueError('Fixed two-group AdamW required')
    expected = (list(model.encoder.parameters()), list(model.decoder.parameters()) + list(model.head.parameters()))
    for group, parameters, name, lr in zip(optimizer.param_groups, expected, ('encoder', 'decoder_head'), (3e-5, 3e-4)):
        if (group.get('name') != name or [id(p) for p in group['params']] != [id(p) for p in parameters]
                or group['lr'] != lr or group['weight_decay'] != 0.01
                or group['betas'] != (0.9, 0.999) or group['eps'] != 1e-8):
            raise ValueError('Fixed optimizer groups/LRs/weight decay/defaults changed')
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError('Nonfinite model state')
    if any(isinstance(v, torch.Tensor) and not torch.isfinite(v).all() for state in optimizer.state.values() for v in state.values()):
        raise ValueError('Nonfinite optimizer state')


def train_binary_epoch(model, dataset, criterion, optimizer, *, device, epoch):
    assert_binary_dataset(dataset)
    assert_binary_model(model)
    if type(criterion) is not BinaryMaskedLoss or type(epoch) is not int or not 1 <= epoch <= 100:
        raise ValueError('Unweighted binary loss and bounded epoch required')
    check_binary_optimizer(model, optimizer)
    dataset.set_epoch(epoch)
    previous, losses, gradient_tensors = model.training, [], 0
    try:
        model.train(True)
        with torch.enable_grad():
            for raw in make_mock_dataloader(dataset, batch_size=1, num_workers=0):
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
            'optimizer_steps': 4, 'finite_gradient_parameter_tensors': gradient_tensors}
    finally:
        optimizer.zero_grad(set_to_none=True)
        model.train(previous)


@torch.no_grad()
def evaluate_binary_tiny(model, dataset, *, device, epoch, capture_maps=False):
    assert_binary_dataset(dataset)
    assert_binary_model(model)
    previous, criterion, metrics = model.training, BinaryMaskedLoss(), BinaryMetrics()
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
            row = {'epoch': epoch, 'sample_id': batch.sample_ids[0], 'fabric_id': raw['fabric_id'][0],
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


def binary_checks(summary, *, gradients_finite, criteria=BinaryCriteria()):
    rows, metric = summary['per_image'], summary['metrics']
    good, ng = [r for r in rows if r['is_good']], [r for r in rows if not r['is_good']]
    finite_loss = all(math.isfinite(summary[k]) for k in ('total', 'cross_entropy', 'foreground_dice_loss'))
    def at_least(value, minimum):
        return value is not None and math.isfinite(value) and value >= minimum
    checks = {'loss_finite': finite_loss, 'logits_finite': len(rows) == 4 and all(r['finite_logits'] for r in rows),
        'gradients_finite': gradients_finite is True,
        'foreground_dice': at_least(metric['foreground_dice'], criteria.foreground_dice),
        'foreground_iou': at_least(metric['foreground_iou'], criteria.foreground_iou),
        'each_ng_dice': len(ng) == 3 and all(at_least(r['dice'], criteria.each_ng_dice) for r in ng),
        'good_foreground_fraction': len(good) == 1 and math.isfinite(good[0]['predicted_foreground_fraction'])
            and good[0]['predicted_foreground_fraction'] <= criteria.maximum_good_foreground_fraction}
    checks['all_met'] = all(checks.values())
    return checks


def advance_binary_gate(streak, checks, *, epoch, criteria=BinaryCriteria()):
    if type(epoch) is not int or not 0 <= epoch <= criteria.max_epochs or type(streak) is not int or streak < 0:
        raise ValueError('Bounded epoch and nonnegative streak required')
    streak = streak + 1 if epoch > 0 and checks['all_met'] else 0
    return streak, streak >= criteria.consecutive_epochs


def recommendation(*, succeeded, failure=None):
    return INCONCLUSIVE if failure else PASSED if succeeded else FAILED

"""Phase 5A observational instrumentation. NEVER changes loss or gradients.

All probability/logit/Dice statistics use valid pixels. TRAIN tiny set only.
Absent-target soft Dice is diagnostic-only, inactive in the approved objective.
"""

import torch

from backend.app.ai.mock_tiny_overfit import LoggedTinyLoss, evaluate_tiny_train, assert_tiny_dataset
from backend.app.ai.mock_training_loop import MockMaskedLoss, MockMaskedMetrics, _masked_scores


@torch.no_grad()
def diagnose_logits(logits, target, valid, class_id):
    scores, labels = _masked_scores(logits.detach(), target, valid)
    if logits.shape[0] != 1 or class_id not in (0, 1, 2, 3):
        raise ValueError('One fixed tiny sample with class ID 0..3 required')
    if torch.any((labels != 0) & (labels != class_id)) or (class_id and not torch.any(labels == class_id)):
        raise ValueError('Tiny GT mapping inconsistent with audited class')
    probs, prediction = scores.softmax(1), scores.argmax(1)
    region = labels == class_id if class_id else torch.zeros_like(labels, dtype=torch.bool)
    outside = ~region
    reference = probs[region] if region.any() else probs
    reference_mean = reference.mean(0)
    fg_candidates = [c for c in range(1, 9) if c != class_id]
    all_candidates = [c for c in range(9) if c != class_id]
    wrong_fg = fg_candidates[int(reference_mean[fg_candidates].argmax())]
    wrong_any = all_candidates[int(reference_mean[all_candidates].argmax())]
    inside = probs[region].mean(0).cpu().tolist() if region.any() else [None] * 9
    outside_mean = probs[outside].mean(0).cpu().tolist() if outside.any() else [None] * 9
    metric = MockMaskedMetrics()
    metric.update(logits, target, valid)
    metrics = metric.compute()
    parts = MockMaskedLoss().to(logits.device).components(logits, target, valid)
    soft_dice = {}
    for c in (1, 2, 3):
        truth = labels == c
        count = int(truth.sum())
        mass = float(probs[:, c].sum())
        numerator = float(2 * probs[truth, c].sum())
        denominator = mass + count
        soft_dice[str(c)] = {'numerator': numerator, 'denominator': denominator,
            'soft_dice': numerator / denominator if denominator else None,
            'gt_pixels': count, 'predicted_probability_mass': mass,
            'active_in_approved_dice_loss': count > 0}
    means, stds = scores.mean(0).cpu().tolist(), scores.std(0, unbiased=False).cpu().tolist()
    minima, maxima = scores.amin(0).cpu().tolist(), scores.amax(0).cpu().tolist()
    histogram = torch.bincount(prediction, minlength=9).cpu().tolist()
    result = {'class_id': class_id, 'valid_pixels': len(labels), 'gt_foreground_pixels': int(region.sum()),
        'predicted_foreground_pixels': int((prediction != 0).sum()), 'predicted_class_histogram': histogram,
        'total_loss': float(parts['total']), 'ce_loss': float(parts['cross_entropy']),
        'foreground_dice_loss': float(parts['foreground_dice_loss']),
        'weighted_ce_contribution': 0.5 * float(parts['cross_entropy']),
        'weighted_dice_contribution': 0.5 * float(parts['foreground_dice_loss']),
        'mean_probability_inside_gt': {'per_class': inside,
            'correct_class': inside[class_id] if class_id else None, 'background': inside[0],
            'strongest_wrong_foreground_class_id': wrong_fg,
            'strongest_wrong_foreground_class': inside[wrong_fg],
            'strongest_wrong_any_class_id': wrong_any, 'strongest_wrong_any_class': inside[wrong_any]},
        'mean_probability_outside_gt': {'per_class': outside_mean,
            'background': outside_mean[0], 'gt_class': outside_mean[class_id] if class_id else None},
        'logits_by_class_valid_only': {str(c): {'mean': means[c], 'std_population': stds[c],
            'min': minima[c], 'max': maxima[c]} for c in range(9)},
        'soft_dice_components': soft_dice,
        'hard_foreground_dice': metrics['mean_dice'], 'hard_foreground_iou': metrics['mean_iou'],
        'hard_gt_class': metrics['per_class'][list(metrics['per_class'])[class_id]] if class_id else None,
        'per_class_hard': metrics['per_class'], 'confusion_matrix': metrics['confusion_matrix'],
        'confusion_1_2_3': [[metrics['confusion_matrix'][i][j] for j in (1, 2, 3)] for i in (1, 2, 3)],
        'good_region_policy': 'Good has no GT defect region; inside means null, outside covers all valid pixels',
        'wrong_class_map_policy': 'strongest wrong FOREGROUND class by mean in GT region; Good uses all valid pixels; background separately reported'}
    return result


class DiagnosticTinyLoss(LoggedTinyLoss):
    def __init__(self, sample_by_class):
        super().__init__()
        if set(sample_by_class) != {0, 1, 2, 3}:
            raise ValueError('Exact fixed tiny class-to-sample mapping required')
        self.sample_by_class = dict(sample_by_class)
        self.current_class = None
        self.epoch = 0
        self.step_rows = []

    def forward(self, logits, target, valid_pixels):
        loss = super().forward(logits, target, valid_pixels)
        fg = target[valid_pixels].unique()
        fg = fg[fg != 0]
        if len(fg) > 1:
            raise ValueError('Unexpected multiple foreground classes in fixed tiny sample')
        self.current_class = int(fg[0]) if len(fg) else 0
        if self.current_class not in self.sample_by_class:
            raise ValueError('Unexpected tiny sample class')
        return loss


@torch.no_grad()
def gradient_observation(model):
    result = {}
    for name in ('encoder', 'decoder', 'head'):
        params = [p for p in getattr(model, name).parameters() if p.requires_grad]
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
            raise ValueError('Missing or nonfinite gradients in diagnostic observation')
        values = torch.cat([p.grad.detach().flatten() for p in params]).double()
        norm = float(values.square().sum().sqrt())
        result[name] = {'l2_norm': norm, 'rms': norm / values.numel()**0.5,
            'parameter_tensors': len(params), 'gradient_elements': values.numel(),
            'nonzero_elements': int(torch.count_nonzero(values))}
    weights = model.head.weight.grad.detach().double().flatten(1)
    bias = model.head.bias.grad.detach().double()
    combined = (weights.square().sum(1) + bias.square()).sqrt().cpu().tolist()
    result['head_output_channels'] = [{'class_id': i, 'combined_weight_bias_l2': v,
        'weight_l2': float(weights[i].square().sum().sqrt()), 'bias_gradient_signed': float(bias[i])}
        for i, v in enumerate(combined)]
    return result


def attach_gradient_logging(model, optimizer, criterion):
    """Observe AFTER approved finite checks, BEFORE AdamW; return None always."""
    if not isinstance(criterion, DiagnosticTinyLoss):
        raise ValueError('Diagnostic loss context required')
    def observe(current_optimizer, args, kwargs):
        c = criterion.current_class
        if c not in criterion.sample_by_class or not criterion.rows:
            raise ValueError('Missing current tiny sample context')
        criterion.step_rows.append({'epoch': criterion.epoch, 'step': len(criterion.step_rows) + 1,
            'sample_id': criterion.sample_by_class[c], 'class_id': c,
            'loss': dict(criterion.rows[-1]), 'learning_rates': [g['lr'] for g in current_optimizer.param_groups],
            'gradients': gradient_observation(model)})
        return None
    return optimizer.register_step_pre_hook(observe)


def evaluate_observed(model, dataset, *, device, epoch, capture_maps=False):
    """One original eval pass, observation hook only; no additional forward."""
    assert_tiny_dataset(dataset)
    raw = [dataset[i] for i in range(4)]
    rows, maps = [], []
    def observe(module, args, output):
        index = len(rows)
        item = raw[index]
        image = item['image'][None].to(device)
        target, valid = item['mask'][None].to(device), item['valid_pixels'][None].to(device)
        if not torch.equal(args[0], image):
            raise ValueError('Evaluation observer sample order/input mismatch')
        diagnostic = diagnose_logits(output, target, valid, int(item['class_id']))
        diagnostic.update(epoch=epoch, sample_id=item['sample_id'], fabric_id=item['fabric_id'])
        rows.append(diagnostic)
        if capture_maps:
            probabilities = output.detach().softmax(1)[0].cpu()
            class_id = int(item['class_id'])
            wrong = diagnostic['mean_probability_inside_gt']['strongest_wrong_foreground_class_id']
            maps.append({'sample_id': item['sample_id'], 'class_id': class_id, 'wrong_foreground_class_id': wrong,
                'image': item['image'], 'target': item['mask'], 'valid': item['valid_pixels'],
                'prediction': output.detach().argmax(1)[0].cpu(),
                'gt_class_probability': probabilities[class_id], 'background_probability': probabilities[0],
                'wrong_class_probability': probabilities[wrong]})
        return None
    handle = model.register_forward_hook(observe)
    try:
        summary, _ = evaluate_tiny_train(model, dataset, device=device)
        if len(rows) != 4:
            raise ValueError('Expected exactly four observations')
        return summary, rows, maps
    finally:
        handle.remove()


def cpu_snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_snapshot(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_snapshot(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_snapshot(v) for v in value)
    return value


def save_diagnostic_checkpoint(path, model, optimizer, *, epoch, metadata):
    if epoch not in (0, 10, 25, 50, 75, 100):
        raise ValueError('Only requested diagnostic snapshot epochs allowed')
    state = model.state_dict()
    if any(not torch.isfinite(v).all() for v in state.values()):
        raise ValueError('Nonfinite diagnostic snapshot forbidden')
    payload = {'schema': 'MOCK_PHASE_5A_DIAGNOSTIC_ONLY_V1', 'epoch': epoch,
        'model_candidate': False, 'production_approved': False, 'release_eligible': False,
        'metadata': metadata, 'model_state': cpu_snapshot(state),
        'optimizer_state': cpu_snapshot(optimizer.state_dict()), 'scheduler_state': None, 'scaler_state': None}
    with path.open('xb') as stream:
        torch.save(payload, stream)

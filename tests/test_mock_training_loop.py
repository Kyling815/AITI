"""Phase 4 analytical unit fixtures are software data, not annotation evidence."""

import math

import pytest
import torch

from backend.app.ai.mock_training_loop import (MockMaskedLoss, MockMaskedMetrics, MockOptimizerConfig,
    build_mock_optimizer, check_finite_gradients, _check_optimizer)
from backend.app.ai.mock_model_baseline import build_mock_baseline


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def fixture():
    logits = torch.zeros((1, 9, 2, 3), requires_grad=True)
    target = torch.tensor([[[0, 1, 7], [0, 0, 0]]])
    valid = torch.tensor([[[True, True, True], [False, False, False]]])
    return logits, target, valid


def test_exact_half_ce_half_foreground_dice_reference():
    logits, target, valid = fixture()
    parts = MockMaskedLoss().components(logits, target, valid)
    # Two present foreground classes, each p mass=3/9, GT mass=1.
    expected_dice = 1 - (2 / 9) / (1 + 3 / 9)
    assert parts['active_foreground_classes'] == 2
    assert parts['cross_entropy'].item() == pytest.approx(math.log(9))
    assert parts['foreground_dice_loss'].item() == pytest.approx(expected_dice)
    assert parts['total'].item() == pytest.approx(0.5 * math.log(9) + 0.5 * expected_dice)
    assert MockMaskedLoss().class_weights is None


def test_padding_never_affects_loss_metrics_or_gradients():
    logits, target, valid = fixture()
    first = MockMaskedLoss()(logits, target, valid)
    first.backward()
    assert torch.count_nonzero(logits.grad.permute(0, 2, 3, 1)[~valid]) == 0
    altered = logits.detach().clone()
    altered[:, :, 1, :] = 999
    changed_target = target.clone()
    changed_target[~valid] = 777  # Ignored, not a valid-region class.
    assert MockMaskedLoss()(altered, changed_target, valid).equal(first.detach())
    m1, m2 = MockMaskedMetrics(), MockMaskedMetrics()
    m1.update(logits, target, valid)
    m2.update(altered, changed_target, valid)
    assert m1.compute() == m2.compute()
    assert m1.compute()['valid_pixels'] == 3


def test_good_only_batch_no_perfect_foreground_reward_and_ce_penalizes_fp():
    logits = torch.zeros((1, 9, 1, 3), requires_grad=True)
    target = torch.zeros((1, 1, 3), dtype=torch.long)
    valid = torch.ones_like(target, dtype=torch.bool)
    loss = MockMaskedLoss()
    parts = loss.components(logits, target, valid)
    assert parts['active_foreground_classes'] == 0 and parts['foreground_dice_loss'].item() == 0
    assert parts['total'].item() == pytest.approx(0.5 * math.log(9))
    parts['total'].backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    good = MockMaskedMetrics()
    good.update(logits, target, valid)
    assert good.compute()['mean_dice'] is None and good.compute()['macro_f1'] is None
    fp = logits.detach().clone()
    fp[:, 8] = 10
    assert loss(fp, target, valid) > parts['total']
    bad = MockMaskedMetrics()
    bad.update(fp, target, valid)
    values = bad.compute()
    assert values['mean_dice'] == 0 and values['mean_iou'] == 0 and values['macro_f1'] == 0
    assert values['per_class']['texture_distortion']['recall'] is None


def test_metrics_known_confusion_all_required_fields_and_foreground_macro():
    target = torch.tensor([[[0, 1, 1, 2, 2]]])
    prediction = torch.tensor([[[0, 1, 0, 2, 1]]])
    logits = torch.nn.functional.one_hot(prediction, 9).permute(0, 3, 1, 2).float()
    metrics = MockMaskedMetrics()
    metrics.update(logits, target, torch.ones_like(target, dtype=torch.bool))
    values = metrics.compute()
    first = values['per_class']['broken_or_loose_yarn']
    assert first['precision'] == 0.5 and first['recall'] == 0.5
    assert first['iou'] == pytest.approx(1 / 3) and first['dice'] == 0.5 and first['f1'] == 0.5
    assert values['macro_recall'] == 0.5 and values['macro_precision'] == 0.75
    assert values['macro_f1'] == pytest.approx((0.5 + 2 / 3) / 2)
    assert values['mean_iou'] == pytest.approx((1 / 3 + 0.5) / 2)
    assert values['mean_dice'] == values['macro_f1']
    assert values['per_class']['stain_or_oil']['dice'] is None


@pytest.mark.parametrize('fault', ['nan', 'inf', 'dtype', 'channels', 'target', 'valid_dtype', 'empty_valid'])
def test_loss_and_metrics_reject_invalid_inputs(fault):
    logits, target, valid = fixture()
    logits = logits.detach()
    if fault in ('nan', 'inf'):
        logits[0, 0, 1, 0] = float(fault)  # Even invalid padding logits fail closed.
    elif fault == 'dtype':
        logits = logits.double()
    elif fault == 'channels':
        logits = logits[:, :8]
    elif fault == 'target':
        target[0, 0, 1] = 9
    elif fault == 'valid_dtype':
        valid = valid.long()
    else:
        valid[:] = False
    with pytest.raises(ValueError):
        MockMaskedLoss()(logits, target, valid)
    with pytest.raises(ValueError):
        MockMaskedMetrics().update(logits, target, valid)


@pytest.mark.parametrize('weights', [[1] * 8, [0] * 9, [-1] * 9, [float('nan')] * 9, [float('inf')] * 9])
def test_invalid_class_weights_rejected(weights):
    with pytest.raises(ValueError):
        MockMaskedLoss(weights)


def test_explicit_configurable_weights_only_affect_ce():
    logits, target, valid = fixture()
    logits = (logits.detach() + torch.arange(9).view(1, 9, 1, 1)).requires_grad_()
    base = MockMaskedLoss().components(logits, target, valid)
    weighted = MockMaskedLoss([1, 20, 1, 1, 1, 1, 1, 1, 1]).components(logits, target, valid)
    assert weighted['cross_entropy'] != base['cross_entropy']
    assert weighted['foreground_dice_loss'].equal(base['foreground_dice_loss'])


@pytest.mark.parametrize('fault', ['missing', 'nan', 'inf'])
def test_gradients_fail_closed(fault):
    model = torch.nn.Linear(2, 2)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    assert check_finite_gradients(model) == 2
    first = next(model.parameters())
    if fault == 'missing':
        first.grad = None
    else:
        first.grad.fill_(float(fault))
    with pytest.raises(ValueError, match='gradients'):
        check_finite_gradients(model)


@pytest.mark.parametrize('kwargs', [{'encoder_lr': 0}, {'decoder_lr': float('nan')}, {'weight_decay': -1}])
def test_optimizer_config_validation(kwargs):
    with pytest.raises(ValueError):
        MockOptimizerConfig(**kwargs)


def test_actual_optimizer_exact_independent_parameter_groups():
    model = build_mock_baseline()
    optimizer = build_mock_optimizer(model)
    assert type(optimizer) is torch.optim.AdamW
    assert [g['lr'] for g in optimizer.param_groups] == [3e-5, 3e-4]
    ids = [id(p) for g in optimizer.param_groups for p in g['params']]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    _check_optimizer(model, optimizer)
    optimizer.param_groups[0]['name'] = 'shared_anomaly_encoder'
    with pytest.raises(ValueError):
        _check_optimizer(model, optimizer)


def test_nonfinite_optimizer_state_rejected_before_any_update():
    model = build_mock_baseline()
    optimizer = build_mock_optimizer(model)
    optimizer.state[next(model.parameters())]['exp_avg'] = torch.tensor(float('nan'))
    with pytest.raises(ValueError, match='optimizer state'):
        _check_optimizer(model, optimizer)

"""Observations must not change gradients, loss, weights or objective semantics."""

from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from backend.app.ai.mock_tiny_diagnostics import (diagnose_logits, DiagnosticTinyLoss,
    gradient_observation, attach_gradient_logging, save_diagnostic_checkpoint, cpu_snapshot)
from backend.app.ai.mock_training_loop import MockMaskedLoss
from scripts.run_mock_tiny_diagnostics import assert_replay_row, new_directory
from scripts import run_mock_tiny_diagnostics as runner
from scripts.analyze_mock_tiny_diagnostics import distribution, summarize_steps
from scripts.inspect_mock_tiny_snapshots import head_loss_decomposition


@pytest.fixture(autouse=True)
def threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def fixture(class_id=1):
    logits = torch.zeros(1, 9, 2, 3, requires_grad=True)
    target = torch.zeros(1, 2, 3, dtype=torch.long)
    if class_id:
        target[0, 0, 1] = class_id
    valid = torch.tensor([[[True, True, True], [False, False, False]]])
    return logits, target, valid


def test_uniform_softdice_components_probability_means_and_logits():
    logits, target, valid = fixture()
    row = diagnose_logits(logits, target, valid, 1)
    components = row['soft_dice_components']['1']
    assert components['gt_pixels'] == 1
    assert components['predicted_probability_mass'] == pytest.approx(3 / 9)
    assert components['numerator'] == pytest.approx(2 / 9)
    assert components['denominator'] == pytest.approx(1 + 3 / 9)
    assert components['soft_dice'] == pytest.approx(1 / 6)
    assert row['mean_probability_inside_gt']['correct_class'] == pytest.approx(1 / 9)
    assert row['mean_probability_outside_gt']['background'] == pytest.approx(1 / 9)
    assert row['predicted_class_histogram'] == [3] + [0] * 8
    assert row['logits_by_class_valid_only']['1'] == {'mean': 0, 'std_population': 0, 'min': 0, 'max': 0}
    assert row['soft_dice_components']['2']['soft_dice'] == 0
    assert not row['soft_dice_components']['2']['active_in_approved_dice_loss']


def test_padding_excluded_from_every_diagnostic():
    logits, target, valid = fixture()
    first = diagnose_logits(logits, target, valid, 1)
    altered = logits.detach().clone()
    altered[:, :, 1] = 1000
    target[~valid] = 777
    assert diagnose_logits(altered, target, valid, 1) == first


def test_good_inside_is_null_not_perfect_dice_and_outside_is_all_valid():
    row = diagnose_logits(*fixture(0), 0)
    assert row['gt_foreground_pixels'] == 0
    assert row['mean_probability_inside_gt']['correct_class'] is None
    assert row['mean_probability_inside_gt']['background'] is None
    assert row['hard_foreground_dice'] is None
    assert row['mean_probability_outside_gt']['background'] == pytest.approx(1 / 9)
    assert all(not x['active_in_approved_dice_loss'] for x in row['soft_dice_components'].values())


def test_class_confusion_and_strongest_wrong_foreground_not_duplicate_background():
    logits, target, valid = fixture(1)
    logits = logits.detach()
    logits[:, 0] = 10
    logits[0, 0, 0, 1] = 0
    logits[0, 2, 0, 1] = 12
    row = diagnose_logits(logits, target, valid, 1)
    assert row['confusion_1_2_3'][0][1] == 1
    assert row['mean_probability_inside_gt']['strongest_wrong_foreground_class_id'] == 2
    assert row['mean_probability_inside_gt']['strongest_wrong_any_class_id'] == 2
    assert row['hard_gt_class']['recall'] == 0


@pytest.mark.parametrize('fault', ['nan', 'inf', 'class_mismatch'])
def test_invalid_observations_fail_closed(fault):
    logits, target, valid = fixture()
    logits = logits.detach()
    if fault == 'class_mismatch':
        target[0, 0, 1] = 3
    else:
        logits[0, 0, 1, 0] = float(fault)
    with pytest.raises(ValueError):
        diagnose_logits(logits, target, valid, 1)


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Conv2d(3, 2, 1)
        self.decoder = torch.nn.Conv2d(2, 2, 1)
        self.head = torch.nn.Conv2d(2, 9, 1)

    def forward(self, image):
        return self.head(self.decoder(self.encoder(image)))


def test_gradient_logging_never_modifies_grads_or_adamw_update():
    control = ToyModel()
    observed = deepcopy(control)
    image = torch.ones(1, 3, 2, 3)
    _, target, valid = fixture()
    a, b = torch.optim.AdamW(control.parameters()), torch.optim.AdamW(observed.parameters())
    loss = DiagnosticTinyLoss({0: 'Good', 1: 'yarn', 2: 'crease', 3: 'fiber'})
    loss.epoch = 1
    handle = attach_gradient_logging(observed, b, loss)
    MockMaskedLoss()(control(image), target, valid).backward()
    loss(observed(image), target, valid).backward()
    before = [p.grad.clone() for p in observed.parameters()]
    stats = gradient_observation(observed)
    assert all(p.grad.equal(g) for p, g in zip(observed.parameters(), before))
    assert len(stats['head_output_channels']) == 9
    a.step()
    b.step()
    handle.remove()
    assert all(x.equal(y) for x, y in zip(control.state_dict().values(), observed.state_dict().values()))
    assert all(p.grad.equal(g) for p, g in zip(observed.parameters(), before))
    assert loss.step_rows[0]['sample_id'] == 'yarn' and loss.step_rows[0]['class_id'] == 1
    assert loss.step_rows[0]['gradients']['head_output_channels'][1]['combined_weight_bias_l2'] > 0


@pytest.mark.parametrize('fault', ['missing', 'nan'])
def test_gradient_observer_rejects_invalid_signal(fault):
    model = ToyModel()
    if fault == 'nan':
        for p in model.parameters():
            p.grad = torch.full_like(p, float('nan'))
    with pytest.raises(ValueError):
        gradient_observation(model)


def test_snapshot_exclusive_diagnostic_only_strict_weights_only_load(tmp_path):
    model = ToyModel()
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / 'diagnostic_state.pt'
    save_diagnostic_checkpoint(path, model, optimizer, epoch=0, metadata={'purpose': 'diagnostic only'})
    payload = torch.load(path, weights_only=True)
    assert not payload['model_candidate'] and not payload['release_eligible'] and not payload['production_approved']
    restored = ToyModel()
    restored.load_state_dict(payload['model_state'], strict=True)
    assert all(x.equal(y) for x, y in zip(model.state_dict().values(), restored.state_dict().values()))
    with pytest.raises(FileExistsError):
        save_diagnostic_checkpoint(path, model, optimizer, epoch=0, metadata={})
    with pytest.raises(ValueError):
        save_diagnostic_checkpoint(tmp_path / 'bad.pt', model, optimizer, epoch=101, metadata={})


def test_cpu_snapshot_detaches_clones_without_mutation():
    tensor = torch.ones(2, requires_grad=True)
    copy = cpu_snapshot({'a': [tensor], 'b': (1, None)})
    assert copy['a'][0].equal(tensor) and not copy['a'][0].requires_grad
    assert copy['a'][0].data_ptr() != tensor.data_ptr()


def test_replay_tolerance_detects_changed_metrics_or_learning_rates():
    row = {'epoch': 1, 'eval_total': 0.7, 'eval_ce': 0.8, 'eval_dice_loss': 0.6,
        'foreground_mean_dice': 0.1, 'foreground_mean_iou': 0.05, 'online_train_loss': 0.8,
        'train_cross_entropy': 1.0, 'train_dice_loss': 0.6,
        'learning_rates': [3e-5, 3e-4], 'per_class_recall': {'one': 0}, 'per_class_dice': {'one': 0}}
    assert assert_replay_row(row, row)
    with pytest.raises(ValueError):
        assert_replay_row({**row, 'eval_total': 0.9}, row)
    with pytest.raises(ValueError):
        assert_replay_row({**row, 'learning_rates': [3e-4, 3e-4]}, row)


@pytest.mark.parametrize('name', ['../escape', '.', 'folder/subdir', 'C:\\escape'])
def test_output_path_rejects_traversal(tmp_path, monkeypatch, name):
    monkeypatch.setattr(runner, 'DEV_ROOT', tmp_path / 'diag')
    with pytest.raises(ValueError):
        new_directory(name)


def test_statistical_aggregation_uses_step_exposure_not_pixel_counts():
    model = ToyModel()
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    stats = gradient_observation(model)
    rows = [{'epoch': e, 'class_id': 1, 'loss': {'total': 1.0, 'cross_entropy': 1.0, 'foreground_dice_loss': 1.0},
             'gradients': deepcopy(stats)} for e in (1, 2)]
    rows[0]['gradients']['encoder']['l2_norm'] = 2
    rows[1]['gradients']['encoder']['l2_norm'] = 4
    summary = summarize_steps(rows)['1']
    assert summary['steps'] == 2 and summary['gradient_groups']['encoder']['mean'] == 3
    assert summary['head_channel_l2']['1']['zero_count'] == 0
    assert distribution([]) is None
    assert distribution([0, 2]) == {'n': 2, 'mean': 1, 'median': 1, 'min': 0, 'max': 2, 'zero_count': 1}


def test_retrospective_gradient_decomposition_never_updates_model_or_grad_fields():
    model = ToyModel()
    _, target, valid = fixture()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    row = head_loss_decomposition(model, model(torch.ones(1, 3, 2, 3)), target, valid)
    assert row['linear_decomposition_max_abs_error'] < 1e-6
    assert row['parameter_grad_fields_untouched'] and all(p.grad is None for p in model.parameters())
    assert all(v.equal(before[k]) for k, v in model.state_dict().items())
    assert row['head_channels'][1]['weighted_ce_l2'] > 0


def test_snapshot_inspection_cli_imports_from_any_working_directory(tmp_path):
    script = Path(__file__).resolve().parents[1] / 'scripts/inspect_mock_tiny_snapshots.py'
    result = subprocess.run([sys.executable, str(script), '--help'], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0 and '--version' in result.stdout

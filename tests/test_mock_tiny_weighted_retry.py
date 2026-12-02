"""Phase 5B software fixtures only, not fabric evaluation evidence."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

from backend.app.ai.mock_tiny_overfit import LoggedTinyLoss, TinyOverfitConfig, overfit_checks
from backend.app.ai.mock_tiny_weighted_retry import (
    APPROVED_WEIGHTS, WeightedTinyLoss, verify_weight_source, diagnose_weighted,
    classify_comparison,
)
from backend.app.ai.mock_training_loop import MockMaskedLoss, MockMaskedMetrics
from backend.app.services.mock_dataset_audit import CLASSES
from scripts import run_mock_tiny_weighted_retry as runner

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def pixels():
    generator = torch.Generator().manual_seed(42)
    return (torch.randn(1, 9, 2, 3, generator=generator, requires_grad=True),
        torch.tensor([[[0, 1, 1], [0, 0, 0]]]),
        torch.tensor([[[True, True, True], [False, False, False]]]))


def test_exact_preexisting_train_only_vector_and_provenance():
    report = json.loads(runner.PHASE4.read_text(encoding='utf-8'))
    assert verify_weight_source(report) == APPROVED_WEIGHTS
    assert len(APPROVED_WEIGHTS) == 9
    report['train_only_prevalence']['candidate_schemes_not_enabled']['inverse_sqrt_frequency_mean_normalized'][0] += 1e-7
    with pytest.raises(ValueError, match='provenance'):
        verify_weight_source(report)


def test_weighted_ce_uses_standard_weighted_mean_and_unchanged_dice(pixels):
    logits, target, valid = pixels
    weighted = WeightedTinyLoss()
    parts = weighted.components(*pixels)
    scores = logits.permute(0, 2, 3, 1)[valid]
    labels = target[valid]
    ce_per_pixel = F.cross_entropy(scores, labels, reduction='none')
    weights = torch.tensor(APPROVED_WEIGHTS, dtype=torch.float32)
    expected = (ce_per_pixel * weights[labels]).sum() / weights[labels].sum()
    assert parts['cross_entropy'].equal(F.cross_entropy(scores, labels, weight=weights))
    assert float(parts['cross_entropy'].detach()) == pytest.approx(float(expected.detach()))
    assert parts['foreground_dice_loss'].equal(MockMaskedLoss().components(*pixels)['foreground_dice_loss'])
    assert parts['total'].equal(0.5 * parts['cross_entropy'] + 0.5 * parts['foreground_dice_loss'])
    assert weighted(*pixels).equal(parts['total'])
    assert all(type(v) is float for v in weighted.rows[0].values())


def test_padding_excluded_from_weighted_loss_gradients_and_metrics(pixels):
    logits, target, valid = pixels
    criterion = WeightedTinyLoss()
    first = criterion(*pixels)
    changed = logits.detach().clone()
    changed[:, :, 1, :] = 1e4
    invalid_target = target.clone()
    invalid_target[~valid] = 900
    assert first.equal(criterion(changed, invalid_target, valid))
    first.backward()
    assert torch.isfinite(logits.grad).all() and torch.count_nonzero(logits.grad[:, :, 1, :]) == 0
    a, b = MockMaskedMetrics(), MockMaskedMetrics()
    a.update(*pixels)
    b.update(changed, invalid_target, valid)
    assert a.compute() == b.compute()


def test_good_only_dice_zero_absent_foreground_not_rewarded(pixels):
    logits, _, valid = pixels
    target = torch.zeros_like(valid, dtype=torch.long)
    parts = WeightedTinyLoss().components(logits, target, valid)
    original = MockMaskedLoss().components(logits, target, valid)
    assert float(parts['foreground_dice_loss']) == 0 and parts['active_foreground_classes'] == 0
    assert torch.allclose(parts['cross_entropy'], original['cross_entropy'])
    good_logits = torch.zeros_like(logits)
    good_logits[:, 0] = 10
    metric = MockMaskedMetrics()
    metric.update(good_logits, target, valid)
    assert metric.compute()['mean_dice'] is None


@pytest.mark.parametrize('poison', ['none', 'value', 'double'])
def test_altered_or_disabled_weights_rejected(pixels, poison):
    criterion = WeightedTinyLoss()
    if poison == 'none':
        criterion.class_weights = None
    elif poison == 'double':
        criterion.double()
    else:
        criterion.class_weights[3] *= 2
    with pytest.raises(ValueError, match='preapproved'):
        criterion(*pixels)


@pytest.mark.parametrize('nonfinite', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_logits_fail_closed(pixels, nonfinite):
    logits, target, valid = pixels
    poisoned = logits.detach().clone()
    poisoned[0, 0, 0, 0] = nonfinite
    with pytest.raises(ValueError, match='Finite'):
        WeightedTinyLoss()(poisoned, target, valid)


def test_original_unweighted_guard_not_relaxed(pixels):
    original = LoggedTinyLoss()
    original.class_weights = torch.tensor(APPROVED_WEIGHTS, dtype=torch.float32)
    with pytest.raises(ValueError, match='No class weighting'):
        original(*pixels)


def test_diagnostics_replace_unweighted_fields_and_define_enrichment(pixels):
    criterion = WeightedTinyLoss()
    row = diagnose_weighted(*pixels, 1, criterion)
    parts = criterion.components(*pixels)
    assert row['ce_class_weighted'] and row['ce_loss'] == float(parts['cross_entropy'])
    assert row['total_loss'] == float(parts['total'])
    assert row['weighted_ce_contribution'] == 0.5 * row['ce_loss']
    assert row['probability_enrichment_inside_over_outside'] == pytest.approx(
        row['mean_probability_inside_gt']['correct_class'] / row['mean_probability_outside_gt']['gt_class'])
    assert row['confusion_1_2_3'] == [[row['confusion_matrix'][i][j] for j in (1, 2, 3)] for i in (1, 2, 3)]


def test_relative_loss_uses_own_weighted_epoch_zero():
    original = json.loads(runner.ORIGINAL.read_text(encoding='utf-8'))
    initial, current = deepcopy(original['initial']), deepcopy(original['final'])
    initial['total'], current['total'] = 2, 0.6
    checks = overfit_checks(initial, current, TinyOverfitConfig())
    assert checks['observed_loss_relative_reduction'] == pytest.approx(0.7)
    assert checks['loss_relative_reduction']
    assert not overfit_checks({**initial, 'total': 1}, current, TinyOverfitConfig())['loss_relative_reduction']
    assert TinyOverfitConfig().consecutive_epochs == 3 and TinyOverfitConfig().max_epochs == 100
    assert not checks['all_met']  # Better loss alone cannot pass hard metrics.


@pytest.mark.parametrize('case,expected', [
    ('pass', 'WEIGHTING HELPED AND OVERFIT PASSED'),
    ('help', 'WEIGHTING HELPED BUT OVERFIT STILL FAILED'),
    ('hurt', 'WEIGHTING HURT'), ('fp', 'WEIGHTING HURT'),
    ('mixed', 'INCONCLUSIVE'), ('failure', 'INCONCLUSIVE')])
def test_predeclared_descriptive_classification(case, expected):
    a = json.loads(runner.ORIGINAL.read_text(encoding='utf-8'))['final']
    b = deepcopy(a)
    b['metrics']['mean_dice'] += 0.1
    b['metrics']['mean_iou'] += 0.1
    if case == 'hurt':
        b['metrics']['mean_dice'], b['metrics']['mean_iou'] = 0.01, 0.01
    if case == 'fp':
        b['per_image'][0]['predicted_foreground_fraction'] = 0.003
    if case == 'mixed':
        b['metrics']['mean_iou'] = 0.01
    assert classify_comparison(a, b, succeeded=case == 'pass', failure='fixture failure' if case == 'failure' else None) == expected


@pytest.mark.parametrize('version', ['../escape', 'C:\\escape', '.', '', 'name/subdir'])
def test_invalid_version_rejected(tmp_path, monkeypatch, version):
    monkeypatch.setattr(runner, 'DEV_ROOT', tmp_path / 'development')
    with pytest.raises(ValueError):
        runner.new_directory(version)


def test_exclusive_artifact_directory_and_json(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'DEV_ROOT', tmp_path / 'development')
    destination = runner.new_directory('fixture_v1')
    runner.json_new(destination / 'config.json', {'fixture': True})
    with pytest.raises(FileExistsError):
        runner.new_directory('fixture_v1')
    with pytest.raises(FileExistsError):
        runner.json_new(destination / 'config.json', {'fixture': False})


def test_cli_has_no_tuning_or_next_phase_options(tmp_path):
    process = subprocess.run([sys.executable, str(ROOT / 'scripts/run_mock_tiny_weighted_retry.py'), '--help'],
        cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert process.returncode == 0
    assert '--version' in process.stdout
    assert '--max-epochs' not in process.stdout and '--lr' not in process.stdout

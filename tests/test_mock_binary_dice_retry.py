"""Phase 5E controlled-ratio software fixtures, never acceptance/quality evidence."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch
from torch.nn import functional as F

from backend.app.ai.mock_binary_diagnostic import (
    BinaryCriteria, BinaryMaskedLoss, BinaryMetrics, remap_binary,
    binary_checks, advance_binary_gate,
)
from backend.app.ai.mock_binary_dice_retry import (
    DiceHeavyLoss, classify_retry, PASSED, IMPROVED, HURT, INCONCLUSIVE,
)
from scripts import run_mock_binary_dice_retry as runner

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def pixels():
    return (torch.tensor([[[[0.2, -0.4, 0.8], [0.1, 0.5, 0.2]],
                           [[-0.1, 0.6, 0.3], [0.4, 0.8, 0.5]]]], requires_grad=True),
        torch.tensor([[[0, 1, 1], [0, 0, 0]]]),
        torch.tensor([[[True, True, True], [False, False, False]]]))


def test_remap_covers_all_audited_classes_without_mutation_or_shared_storage():
    source = torch.arange(9, dtype=torch.int64).reshape(1, 3, 3)
    before = source.clone()
    binary = remap_binary(source)
    assert torch.equal(source, before)
    assert torch.equal(binary, (source != 0).long())
    assert source.data_ptr() != binary.data_ptr() and set(binary.flatten().tolist()) == {0, 1}


@pytest.mark.parametrize('poison', ['negative', 'nine', 'float', 'shape'])
def test_invalid_original_labels_refused(poison):
    mask = torch.zeros(1, 2, 2, dtype=torch.int64)
    if poison == 'negative': mask[0, 0, 0] = -1
    if poison == 'nine': mask[0, 0, 0] = 9
    if poison == 'float': mask = mask.float()
    if poison == 'shape': mask = mask[0]
    with pytest.raises(ValueError, match='Original'):
        remap_binary(mask)


def test_exact_unweighted_binary_ce_and_foreground_dice(pixels):
    logits, target, valid = pixels
    parts = DiceHeavyLoss().components(*pixels)
    scores = logits.permute(0, 2, 3, 1)[valid]
    labels = target[valid]
    probabilities = scores.softmax(1)[:, 1]
    expected_dice_loss = 1 - 2 * probabilities[labels == 1].sum() / (probabilities.sum() + (labels == 1).sum())
    assert parts['cross_entropy'].equal(F.cross_entropy(scores, labels))
    assert parts['foreground_dice_loss'].equal(expected_dice_loss)
    assert parts['total'].equal(0.25 * parts['cross_entropy'] + 0.75 * expected_dice_loss)
    with pytest.raises(TypeError):
        DiceHeavyLoss(class_weights=[1, 2])


def test_padding_cannot_affect_loss_confusion_or_gradients(pixels):
    logits, target, valid = pixels
    loss = DiceHeavyLoss()(*pixels)
    changed, poisoned_target = logits.detach().clone(), target.clone()
    changed[:, :, 1] = 1e4
    poisoned_target[~valid] = 777
    assert loss.equal(DiceHeavyLoss()(changed, poisoned_target, valid))
    a, b = BinaryMetrics(), BinaryMetrics()
    a.update(*pixels)
    b.update(changed, poisoned_target, valid)
    assert a.compute() == b.compute()
    loss.backward()
    assert torch.count_nonzero(logits.grad[:, :, 1]) == 0 and torch.isfinite(logits.grad).all()


def test_good_only_dice_zero_not_perfect_foreground(pixels):
    logits, _, valid = pixels
    target = torch.zeros_like(valid, dtype=torch.int64)
    parts = DiceHeavyLoss().components(logits, target, valid)
    assert float(parts['foreground_dice_loss'].detach()) == 0
    parts['total'].backward()
    assert torch.isfinite(logits.grad).all()
    good = torch.zeros_like(logits)
    good[:, 0] = 20
    metric = BinaryMetrics()
    metric.update(good, target, valid)
    assert metric.compute()['foreground_dice'] is None
    assert metric.compute()['foreground_iou'] is None
    fp = good.flip(1)
    metric = BinaryMetrics()
    metric.update(fp, target, valid)
    assert metric.compute()['foreground_dice'] == 0 and metric.compute()['foreground_recall'] is None


def test_binary_confusion_dice_iou_recall_known_counts():
    target = torch.tensor([[[1, 1, 0, 0]]])
    valid = torch.ones_like(target, dtype=torch.bool)
    logits = torch.tensor([[[[0., 1., 0., 1.]], [[1., 0., 1., 0.]]]])
    metric = BinaryMetrics()
    metric.update(logits, target, valid)
    result = metric.compute()
    assert result['confusion_matrix'] == [[1, 1], [1, 1]]
    assert result['foreground_dice'] == result['foreground_recall'] == 0.5
    assert result['foreground_iou'] == pytest.approx(1 / 3)


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_logits_fail_closed(pixels, value):
    logits, target, valid = pixels
    logits = logits.detach().clone()
    logits[0, 0, 0, 0] = value
    with pytest.raises(ValueError, match='Finite'):
        DiceHeavyLoss()(logits, target, valid)


@pytest.mark.parametrize('kwargs', [{'max_epochs': 101}, {'foreground_dice': 0.85}, {'foreground_iou': 0.75},
    {'each_ng_dice': 0.75}, {'maximum_good_foreground_fraction': 0.01}, {'consecutive_epochs': 1}])
def test_exact_criteria_cannot_be_relaxed(kwargs):
    with pytest.raises(ValueError, match='predeclared'):
        BinaryCriteria(**kwargs)


def summary_fixture():
    rows = [{'is_good': True, 'predicted_foreground_fraction': 0, 'finite_logits': True}]
    rows += [{'is_good': False, 'dice': 0.95, 'finite_logits': True} for _ in range(3)]
    return {'total': 0.1, 'cross_entropy': 0.1, 'foreground_dice_loss': 0.1,
        'metrics': {'foreground_dice': 0.95, 'foreground_iou': 0.90}, 'per_image': rows}


@pytest.mark.parametrize('poison', ['dice', 'iou', 'one_ng', 'good_fp', 'nan_loss', 'gradients', 'logits'])
def test_all_required_checks_and_no_majority_background_shortcut(poison):
    summary = summary_fixture()
    finite_grads = True
    if poison == 'dice': summary['metrics']['foreground_dice'] = 0.89
    if poison == 'iou': summary['metrics']['foreground_iou'] = 0.79
    if poison == 'one_ng': summary['per_image'][1]['dice'] = 0.84
    if poison == 'good_fp': summary['per_image'][0]['predicted_foreground_fraction'] = 0.00201
    if poison == 'nan_loss': summary['total'] = float('nan')
    if poison == 'gradients': finite_grads = False
    if poison == 'logits': summary['per_image'][1]['finite_logits'] = False
    assert not binary_checks(summary, gradients_finite=finite_grads)['all_met']


def test_exact_boundary_and_three_consecutive_epochs_with_reset():
    summary = summary_fixture()
    summary['metrics'].update(foreground_dice=0.90, foreground_iou=0.80)
    for row in summary['per_image'][1:]: row['dice'] = 0.85
    summary['per_image'][0]['predicted_foreground_fraction'] = 0.002
    checks = binary_checks(summary, gradients_finite=True)
    assert checks['all_met']
    assert advance_binary_gate(0, checks, epoch=0) == (0, False)
    assert advance_binary_gate(0, checks, epoch=1) == (1, False)
    assert advance_binary_gate(1, checks, epoch=2) == (2, False)
    assert advance_binary_gate(2, checks, epoch=3) == (3, True)
    assert advance_binary_gate(2, {'all_met': False}, epoch=3) == (0, False)
    with pytest.raises(ValueError): advance_binary_gate(0, checks, epoch=101)


def classification_summary(dice=0., iou=0., good_fraction=0.):
    rows = [{'sample_id': 'good', 'is_good': True, 'predicted_foreground_fraction': good_fraction}]
    rows += [{'sample_id': str(i), 'is_good': False, 'dice': dice} for i in range(3)]
    return {'metrics': {'foreground_dice': dice, 'foreground_iou': iou}, 'per_image': rows}


@pytest.mark.parametrize('case,expected', [
    ('passed', PASSED), ('improved', IMPROVED), ('hurt', HURT),
    ('nochange', INCONCLUSIVE), ('mixed', INCONCLUSIVE), ('failure', INCONCLUSIVE)])
def test_predeclared_classification_not_gate_relaxation(case, expected):
    baseline = classification_summary()
    final = classification_summary(0.6, 0.45)
    if case == 'hurt': final['per_image'][0]['predicted_foreground_fraction'] = 0.003
    if case == 'nochange': final = classification_summary()
    if case == 'mixed': final['metrics']['foreground_iou'] = 0
    assert classify_retry(baseline, final, succeeded=case == 'passed',
        failure='fixture error' if case == 'failure' else None) == expected


def test_components_identical_to_phase5c_only_outer_gradient_combination_changes(pixels):
    old = BinaryMaskedLoss().components(*pixels)
    new = DiceHeavyLoss().components(*pixels)
    assert torch.equal(old['cross_entropy'], new['cross_entropy'])
    assert torch.equal(old['foreground_dice_loss'], new['foreground_dice_loss'])
    ce_grad = torch.autograd.grad(new['cross_entropy'], pixels[0], retain_graph=True)[0]
    dice_grad = torch.autograd.grad(new['foreground_dice_loss'], pixels[0], retain_graph=True)[0]
    total_grad = torch.autograd.grad(new['total'], pixels[0])[0]
    assert torch.allclose(total_grad, .25 * ce_grad + .75 * dice_grad, atol=1e-7)


@pytest.mark.parametrize('field', ['foreground_dice', 'foreground_iou'])
def test_classifier_does_not_convert_nonfinite_evidence_to_improvement(field):
    final = classification_summary(0.6, 0.45)
    final['metrics'][field] = float('nan')
    assert classify_retry(classification_summary(), final, succeeded=False) == INCONCLUSIVE


@pytest.mark.parametrize('version', ['../escape', '.', '', 'C:\\outside', 'sub/path'])
def test_invalid_artifact_directory_refused(tmp_path, monkeypatch, version):
    monkeypatch.setattr(runner, 'DEV_ROOT', tmp_path / 'development')
    with pytest.raises(ValueError): runner.new_directory(version)


def test_directory_and_json_exclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'DEV_ROOT', tmp_path / 'development')
    directory = runner.new_directory('fixture_v1')
    runner.json_new(directory / 'metadata.json', {'software_fixture': True})
    with pytest.raises(FileExistsError): runner.new_directory('fixture_v1')
    with pytest.raises(FileExistsError): runner.json_new(directory / 'metadata.json', {})


def test_maps_are_probabilities_not_serialized_remapped_training_masks(tmp_path):
    valid = torch.ones(256, 256, dtype=torch.bool)
    valid[:32] = False
    valid[-32:] = False
    target = torch.zeros(256, 256, dtype=torch.int64)
    target[50:55, 80:100] = 1
    item = {'sample_id': 'SOFTWARE_FIXTURE', 'image': torch.full((3, 256, 256), 0.5),
        'target': target, 'prediction': target.clone(), 'valid': valid,
        'foreground_probability': torch.full((256, 256), 0.4)}
    original = target.clone()
    runner.write_probability_maps(tmp_path, 0, [item], [{'software_fixture': True}])
    assert torch.equal(target, original)
    directory = tmp_path / 'epoch_000/SOFTWARE_FIXTURE'
    probability = np.load(directory / 'foreground_probability.npy', allow_pickle=False)
    assert probability.dtype == np.float32
    assert np.all(probability[valid.numpy()] == np.float32(0.4)) and not probability[~valid.numpy()].any()
    assert np.all(np.asarray(Image.open(directory / 'foreground_probability.png'))[:32] == 100)
    assert not any('mask' in p.name or p.suffix == '.pt' for p in tmp_path.rglob('*') if p.is_file())
    with pytest.raises(FileExistsError): runner.write_probability_maps(tmp_path, 0, [item], [])


def test_cli_help_from_any_cwd_has_no_tuning_flags(tmp_path):
    process = subprocess.run([sys.executable, str(ROOT / 'scripts/run_mock_binary_dice_retry.py'), '--help'],
        cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert process.returncode == 0 and '--version' in process.stdout
    assert '--max-epochs' not in process.stdout and '--lr' not in process.stdout

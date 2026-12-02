"""Phase 5 software-only unit fixtures; no production thresholds/evidence."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from backend.app.ai.mock_tiny_overfit import TinyOverfitConfig, select_tiny_samples, overfit_checks, LoggedTinyLoss
from backend.app.ai.mock_training_loop import MockMaskedLoss
from backend.app.services.mock_dataset_audit import CLASSES
from scripts import run_mock_tiny_overfit as runner


def fake_source():
    rows = []
    for partition in ('test', 'validation', 'train'):
        for fabric in ('fabric_001', 'fabric_002'):
            for i, name in enumerate(CLASSES[:4]):
                sample = SimpleNamespace(sample_id=f'{partition}_{fabric}_{i}', split=partition,
                    fabric_id=fabric, label='normal' if i == 0 else 'defect', binary_class_name=None if i == 0 else name)
                rows.append((sample, 'SOFTWARE_METADATA_FIXTURE_ONLY'))
    return SimpleNamespace(records=tuple(reversed(rows)))


def metric_fixture(loss=0.1, dice=0.95, iou=0.90):
    classes = {name: {'target_pixels': 20 if i in (1, 2, 3) else 0,
                      'dice': dice if i in (1, 2, 3) else None} for i, name in enumerate(CLASSES)}
    rows = [{'is_good': True, 'predicted_foreground_fraction': 0}]
    rows += [{'is_good': False, 'foreground_mean_dice': dice} for _ in range(3)]
    return {'total': loss, 'metrics': {'mean_dice': dice, 'mean_iou': iou, 'per_class': classes}, 'per_image': rows}


def test_deterministic_metadata_only_train_selection_and_composition():
    source = fake_source()
    ids = select_tiny_samples(source)
    assert ids == ('train_fabric_001_0', 'train_fabric_001_1', 'train_fabric_002_2', 'train_fabric_001_3')
    assert ids == select_tiny_samples(SimpleNamespace(records=tuple(reversed(source.records))))
    assert all(name.startswith('train_') for name in ids)


def test_missing_train_classes_or_good_fails_without_using_heldout():
    source = fake_source()
    source.records = tuple(r for r in source.records if not (r[0].split == 'train' and r[0].label == 'normal'))
    with pytest.raises(ValueError):
        select_tiny_samples(source)


@pytest.mark.parametrize('kwargs', [{'max_epochs': 101}, {'max_epochs': 0}, {'max_epochs': True},
    {'consecutive_epochs': 0}, {'minimum_dice_gain': float('nan')}, {'minimum_foreground_iou': 1.1}])
def test_budget_and_criteria_validation(kwargs):
    with pytest.raises(ValueError):
        TinyOverfitConfig(**kwargs)


def test_predeclared_checks_pass_only_with_multiple_foreground_conditions():
    initial = metric_fixture(loss=1.2, dice=0.01, iou=0.005)
    assert overfit_checks(initial, metric_fixture(), TinyOverfitConfig())['all_met']


@pytest.mark.parametrize('failure', ['low_loss_reduction', 'low_dice', 'low_iou', 'one_ng_failure', 'one_class_failure', 'good_fp', 'nonfinite'])
def test_accuracy_or_loss_alone_cannot_pass_overfit(failure):
    initial, current = metric_fixture(loss=1.2, dice=0.01, iou=0.005), metric_fixture()
    if failure == 'low_loss_reduction':
        current['total'] = 1.1
    elif failure == 'low_dice':
        current['metrics']['mean_dice'] = 0.1
    elif failure == 'low_iou':
        current['metrics']['mean_iou'] = 0.1
    elif failure == 'one_ng_failure':
        current['per_image'][1]['foreground_mean_dice'] = 0.2
    elif failure == 'one_class_failure':
        current['metrics']['per_class'][CLASSES[1]]['dice'] = 0.2
    elif failure == 'good_fp':
        current['per_image'][0]['predicted_foreground_fraction'] = 0.05
    else:
        current['total'] = float('nan')
    assert not overfit_checks(initial, current, TinyOverfitConfig())['all_met']


def test_logged_loss_is_exact_phase4_loss_and_does_not_retain_graph():
    logits = torch.randn(1, 9, 2, 3, requires_grad=True)
    mask = torch.tensor([[[0, 1, 1], [0, 0, 0]]])
    valid = torch.tensor([[[True, True, True], [False, False, False]]])
    criterion = LoggedTinyLoss()
    got = criterion(logits, mask, valid)
    assert got.equal(MockMaskedLoss()(logits, mask, valid))
    got.backward()
    assert torch.isfinite(logits.grad).all()
    assert all(type(v) is float for v in criterion.rows[0].values())
    assert criterion.class_weights is None


@pytest.mark.parametrize('version', ['../escape', 'C:\\escape', '.', '', 'name/subdir'])
def test_invalid_output_version_refused(tmp_path, monkeypatch, version):
    monkeypatch.setattr(runner, 'DEV_ROOT', tmp_path / 'development')
    with pytest.raises(ValueError):
        runner.new_directory(version)


def test_exclusive_output_directory_and_json_never_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'DEV_ROOT', tmp_path / 'development')
    directory = runner.new_directory('software_v1')
    with pytest.raises(FileExistsError):
        runner.new_directory('software_v1')
    runner.json_new(directory / 'config.json', {'original': True})
    with pytest.raises(FileExistsError):
        runner.json_new(directory / 'config.json', {'original': False})


def test_visuals_are_derived_masks_and_preserve_valid_region(tmp_path):
    valid = torch.ones(8, 8, dtype=torch.bool)
    valid[0] = False
    target = torch.zeros(8, 8, dtype=torch.long)
    target[3:5, 2:6] = 1
    pred = target.clone()
    pred[0] = 8  # Must not appear as valid prediction in exported mask.
    result = runner.write_visuals(tmp_path, [{'sample_id': 'RAM_SOFTWARE_FIXTURE', 'image': torch.full((3, 8, 8), 0.5),
        'target': target, 'prediction': pred, 'valid': valid}])
    assert len(result) == 8
    saved = np.asarray(Image.open(tmp_path / 'RAM_SOFTWARE_FIXTURE/predicted_mask_ids.png'))
    assert set(np.unique(saved)) == {0, 1} and not saved[0].any()
    assert (tmp_path / 'contact_sheet.png').is_file()


def test_curve_writer_exclusive_and_handles_initial_only(tmp_path):
    history = [{'epoch': 0, 'eval_total': 1.2, 'online_train_loss': None, 'foreground_mean_dice': 0, 'foreground_mean_iou': 0}]
    runner.write_curve(tmp_path, history)
    assert Image.open(tmp_path / 'curves.png').size == (1100, 440)
    with pytest.raises(FileExistsError):
        runner.write_curve(tmp_path, history)

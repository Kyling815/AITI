"""Phase5F numeric/statistical, fail-closed and checkpoint software fixtures."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from backend.app.ai.mock_decoder_head_diagnostics import (
    compare_tree, ReplayMismatch, require_fidelity, distribution, cosine,
    feature_regions, coverage_masks, gradient_pair, spatial_gradient,
    save_checkpoint, load_checkpoint, ATOL,
)

from backend.app.ai.mock_binary_diagnostic import build_binary_baseline
from scripts import run_mock_decoder_head_diagnostics as runner


def test_explicit_tolerance_float_and_exact_provenance():
    assert compare_tree({'x': .500001, 'count': 3, 'ids': ['a'], 'empty': None},
        {'x': .5, 'count': 3, 'ids': ['a'], 'empty': None})['matched']


@pytest.mark.parametrize('actual,expected', [
    ({'x': .6}, {'x': .5}), ({'x': float('nan')}, {'x': .5}),
    ({'x': float('inf')}, {'x': .5}), ({'x': 3.}, {'x': 3}),
    ({'x': False}, {'x': 0}), ({'x': 'train2'}, {'x': 'train'}),
    ({'x': []}, {'x': None}), ({'y': 1}, {'x': 1}), ([1], [1, 2])])
def test_material_replay_difference_refused(actual, expected):
    with pytest.raises(ReplayMismatch):
        compare_tree(actual, expected)


@pytest.mark.parametrize('value', [None, {}, {'status': 'PASS', 'epochs_verified': 100},
    {'status': 'REPLAY MISMATCH', 'epochs_verified': 101}])
def test_no_diagnostics_without_complete_fidelity(value):
    with pytest.raises(ReplayMismatch):
        require_fidelity(value)


def test_distribution_quantiles_population_std_and_empty_nulls():
    result = distribution(torch.tensor([0., 1., 2., 3., 4.]))
    assert result['mean'] == result['median'] == result['p50'] == 2
    assert result['std'] == pytest.approx(np.sqrt(2))
    assert result['p05'] == pytest.approx(.2)
    assert result['p95'] == pytest.approx(3.8)
    assert distribution(torch.tensor([]))['mean'] is None
    with pytest.raises(ValueError):
        distribution(torch.tensor([float('nan')]))


def test_feature_regions_exclude_padding_and_no_fake_cosine_on_zero_vector():
    features = torch.zeros(1, 2, 4, 4)
    target = torch.zeros(4, 4, dtype=torch.bool)
    target[1, 1] = True
    valid = torch.ones_like(target)
    valid[0] = False
    features[0, :, 0] = 100
    features[0, :, 2:] = 2
    r = feature_regions(features, target, valid)
    assert r['gt_foreground']['pixels'] == 1
    assert r['valid_non_gt']['pixels'] == 11
    assert r['gt_foreground']['zero_feature_vector_fraction'] == 1
    assert r['within_gt_variance'] == 0
    assert r['cosine_similarity'] is None
    assert r['mean_feature_vector_distance'] == pytest.approx(np.sqrt(2) * 16 / 11)


def test_lower_resolution_coverage_is_not_nearest_neighbor_label_erasure():
    target = torch.zeros(4, 4, dtype=torch.bool)
    target[1, 1] = True
    fg, bg, valid, coverage = coverage_masks(target, torch.ones_like(target), (1, 1))
    assert fg.item() and not bg.item() and valid.item()
    assert coverage.item() == pytest.approx(1/16)


def test_weighted_gradient_opposition_and_zero_direction_null():
    ce = torch.tensor([1., 2.])
    dice = -ce * .5
    r = gradient_pair(ce, dice, ce + dice)
    assert r['oppose'] and r['ce_dice_cosine'] == pytest.approx(-1)
    assert r['combined']['l2_norm'] == pytest.approx(np.sqrt(1.25))
    assert cosine(torch.zeros(2), ce) is None
    with pytest.raises(ValueError, match='linearity'):
        gradient_pair(ce, dice, torch.zeros(2))


def test_spatial_gradient_does_not_hide_gt_in_global_norm():
    gradient = torch.zeros(1, 2, 4, 4)
    target = torch.zeros(4, 4, dtype=torch.bool)
    target[1, 1] = True
    valid = torch.ones_like(target)
    gradient[:, :, 1, 1] = 2
    r = spatial_gradient(gradient, target, valid)
    assert r['gt_foreground']['l2_norm'] > 0
    assert r['valid_non_gt']['l2_norm'] == 0


@pytest.mark.parametrize('version', ['../escape', '.', '', 'C:\\outside', 'sub/path'])
def test_exclusive_scoped_directory_rejects_escape(tmp_path, monkeypatch, version):
    monkeypatch.setattr(runner, 'DEV_ROOT', tmp_path / 'diagnostics')
    with pytest.raises(ValueError):
        runner.new_directory(version)


def test_exclusive_directory_does_not_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'DEV_ROOT', tmp_path / 'diagnostics')
    runner.new_directory('fixture_v1')
    with pytest.raises(FileExistsError):
        runner.new_directory('fixture_v1')


def test_diagnostic_checkpoint_markers_and_strict_roundtrip(tmp_path):
    model = build_binary_baseline()
    path = tmp_path / 'diagnostic_state.pt'
    save_checkpoint(path, model, epoch=0, metadata={'software_fixture': True})
    payload = torch.load(path, weights_only=True)
    assert payload['diagnostic_only'] and not payload['release_eligible'] and not payload['production_candidate']
    assert not payload['resumable_training_checkpoint']
    assert load_checkpoint(path, model, epoch=0) == {'software_fixture': True}
    with pytest.raises(FileExistsError):
        save_checkpoint(path, model, epoch=0, metadata={})
    with pytest.raises(ValueError):
        load_checkpoint(path, model, epoch=10)
    with pytest.raises(ValueError):
        save_checkpoint(tmp_path / 'bad.pt', model, epoch=1, metadata={})


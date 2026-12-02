"""Actual fixed TRAIN dataset, approved model/loop, logging-only equivalence."""

import json
from pathlib import Path

import pytest
import torch

from backend.app.ai.mock_model_baseline import build_mock_baseline, tensor_sha256
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from backend.app.ai.mock_tiny_overfit import LoggedTinyLoss, evaluate_tiny_train, train_tiny_epoch
from backend.app.ai.mock_training_loop import build_mock_optimizer
from backend.app.ai.mock_tiny_diagnostics import DiagnosticTinyLoss, attach_gradient_logging, evaluate_observed, save_diagnostic_checkpoint
from scripts.run_mock_tiny_diagnostics import verify_reference

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def dataset():
    source = MockDatasetSource(ROOT / 'Data/Mock_Data')
    original = json.loads((ROOT / 'docs/training/development/mock_phase_5/20261019_tiny_v1/result.json').read_text(encoding='utf-8'))
    return verify_reference(original, source)


@pytest.fixture(autouse=True)
def threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def test_actual_eval_observer_bitwise_summary_and_state_unchanged(dataset):
    model = build_mock_baseline()
    before = {k: tensor_sha256(v) for k, v in model.state_dict().items()}
    plain, _ = evaluate_tiny_train(model, dataset, device='cpu')
    observed, rows, maps = evaluate_observed(model, dataset, device='cpu', epoch=0, capture_maps=True)
    assert plain == observed
    assert len(rows) == len(maps) == 4
    assert [r['gt_foreground_pixels'] for r in rows] == [0, 85, 1024, 53]
    assert all(sum(r['predicted_class_histogram']) == 49152 for r in rows)
    assert before == {k: tensor_sha256(v) for k, v in model.state_dict().items()}
    assert not model._forward_hooks and not any(p.grad is not None for p in model.parameters())


def test_actual_one_epoch_logging_only_preserves_all_model_updates(dataset):
    control, observed = build_mock_baseline(), build_mock_baseline()
    control_loss = LoggedTinyLoss()
    logged_loss = DiagnosticTinyLoss({0: dataset.sample_ids[0], 1: dataset.sample_ids[1], 2: dataset.sample_ids[2], 3: dataset.sample_ids[3]})
    a, b = build_mock_optimizer(control), build_mock_optimizer(observed)
    handle = attach_gradient_logging(observed, b, logged_loss)
    logged_loss.epoch = 1
    plain = train_tiny_epoch(control, dataset, control_loss, a, device='cpu', epoch=1)
    logged = train_tiny_epoch(observed, dataset, logged_loss, b, device='cpu', epoch=1)
    handle.remove()
    assert plain == logged
    assert all(x.equal(y) for x, y in zip(control.state_dict().values(), observed.state_dict().values()))
    assert len(logged_loss.step_rows) == 4
    assert {r['class_id'] for r in logged_loss.step_rows} == {0, 1, 2, 3}
    assert all(len(r['gradients']['head_output_channels']) == 9 for r in logged_loss.step_rows)
    assert all(p.grad is None for p in observed.parameters())


def test_actual_snapshot_model_optimizer_cpu_roundtrip_without_registry(dataset, tmp_path):
    model = build_mock_baseline()
    optimizer = build_mock_optimizer(model)
    path = tmp_path / 'diagnostic_only.pt'
    save_diagnostic_checkpoint(path, model, optimizer, epoch=0, metadata={'sample_ids': list(dataset.sample_ids), 'diagnostic_only': True})
    payload = torch.load(path, map_location='cpu', weights_only=True)
    restored = build_mock_baseline(seed=99)
    restored.load_state_dict(payload['model_state'], strict=True)
    assert not payload['release_eligible'] and not payload['model_candidate']
    assert all(x.equal(y) for x, y in zip(model.state_dict().values(), restored.state_dict().values()))
    assert {r[0].split for r in dataset.records} == {'train'}

"""Actual Mock loader/model train+validation only. Never iterate TEST here."""

import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest
import torch

from backend.app.ai.mock_model_baseline import build_mock_baseline, tensor_sha256
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource, make_mock_dataloader
from backend.app.ai.mock_training_loop import (MockMaskedLoss, build_mock_optimizer, train_one_epoch,
    validate_one_epoch, train_pixel_prevalence, _check_loader, make_training_smoke_loader)
from backend.app.ai.dense_feature_extractor import SharedDenseResNet18

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def source():
    return MockDatasetSource(ROOT / 'Data/Mock_Data')


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_actual_one_batch_train_validate_and_anomaly_independence(source):
    model = build_mock_baseline()
    anomaly = SharedDenseResNet18(device='cpu', use_pretrained_weights=True)
    before_anomaly = {k: tensor_sha256(v) for k, v in anomaly.model.state_dict().items()}
    anomaly_storages = {v.untyped_storage().data_ptr() for v in anomaly.model.state_dict().values()}
    assert all(v.untyped_storage().data_ptr() not in anomaly_storages for v in model.state_dict().values())
    initial = {k: tensor_sha256(v) for k, v in model.state_dict().items()}
    result = train_one_epoch(model, make_training_smoke_loader(source), MockMaskedLoss(),
                             build_mock_optimizer(model), max_batches=1)
    assert result['optimizer_steps'] == 1 and result['finite_gradient_parameter_tensors'] > 0
    assert result['input_shape'] == [1, 3, 256, 256] and result['logits_shape'] == [1, 9, 256, 256]
    assert result['normalization_count'] == 1 and result['metrics']['valid_pixels'] > 0
    assert tensor_sha256(model.encoder.conv1.weight) != initial['encoder.conv1.weight']
    assert tensor_sha256(model.head.weight) != initial['head.weight']
    # Frozen encoder BN buffers must not change even during the one train step.
    assert all(tensor_sha256(v) == initial[k] for k, v in model.state_dict().items()
               if 'running_' in k or 'num_batches_tracked' in k)
    before_eval = {k: tensor_sha256(v) for k, v in model.state_dict().items()}
    first = validate_one_epoch(model, make_mock_dataloader(source.dataset('validation')), MockMaskedLoss(), max_batches=1)
    second = validate_one_epoch(model, make_mock_dataloader(source.dataset('validation')), MockMaskedLoss(), max_batches=1)
    assert first == second and first['optimizer_steps'] == 0
    assert before_eval == {k: tensor_sha256(v) for k, v in model.state_dict().items()}
    assert before_anomaly == {k: tensor_sha256(v) for k, v in anomaly.model.state_dict().items()}
    assert all(p.grad is None for p in model.parameters()) and not model.training


def test_train_only_prevalence_and_no_weight_selection(source, monkeypatch):
    real_dataset = source.dataset
    calls = []
    def only_train(partition, config=None):
        calls.append(partition)
        assert partition == 'train'
        return real_dataset(partition, config)
    monkeypatch.setattr(source, 'dataset', only_train)
    values = train_pixel_prevalence(source)
    assert calls == ['train'] and values['images'] == 172
    assert values['good_images'] == 95 and values['defect_images'] == 77
    assert values['valid_pixels'] == 172 * 256 * 192
    assert sum(c['valid_pixels'] for c in values['classes']) == values['valid_pixels']
    assert values['foreground_pixels'] == sum(c['valid_pixels'] for c in values['classes'][1:]) > 0
    assert all(c['valid_pixels'] > 0 for c in values['classes'])
    assert sum(c['frequency'] for c in values['classes']) == pytest.approx(1)
    assert not values['class_weighting_enabled'] and values['selected_ce_weights'] is None


@pytest.mark.parametrize('fault', ['nan_loss', 'inf_loss', 'nan_gradient', 'inf_gradient', 'nan_logits', 'double_normalization'])
def test_no_optimizer_step_on_invalid_training(source, monkeypatch, fault):
    model = build_mock_baseline()
    criterion = MockMaskedLoss()
    optimizer = build_mock_optimizer(model)
    initial = {k: tensor_sha256(v) for k, v in model.state_dict().items()}
    step = Mock(side_effect=AssertionError('Optimizer must not step on invalid training'))
    monkeypatch.setattr(optimizer, 'step', step)
    handle = None
    if fault in ('nan_loss', 'inf_loss'):
        monkeypatch.setattr(criterion, 'forward', lambda *args: torch.tensor(float(fault.split('_')[0]), requires_grad=True))
    elif fault in ('nan_gradient', 'inf_gradient'):
        handle = model.head.weight.register_hook(lambda g: torch.full_like(g, float(fault.split('_')[0])))
    elif fault == 'nan_logits':
        handle = model.head.register_forward_hook(lambda m, a, out: out * float('nan'))
    else:
        # Incorrect second normalization at conv1 must be rejected by the trusted hook.
        handle = model.encoder.conv1.register_forward_pre_hook(lambda m, args: ((args[0] - model.rgb_mean) / model.rgb_std,))
    try:
        with pytest.raises(ValueError):
            train_one_epoch(model, make_mock_dataloader(source.dataset('train')), criterion, optimizer, max_batches=1)
    finally:
        if handle is not None:
            handle.remove()
    step.assert_not_called()
    assert initial == {k: tensor_sha256(v) for k, v in model.state_dict().items()}
    assert all(p.grad is None for p in model.parameters())


def test_reject_wrong_partition_before_iteration_without_loading_test(source):
    loader = make_mock_dataloader(source.dataset('validation'))
    with pytest.raises(ValueError, match='TEST forbidden'):
        _check_loader(loader, 'train')
    # Metadata-only poison: no TEST source dataset is created or read.
    loader.dataset.partition = 'test'
    with pytest.raises(ValueError, match='TEST forbidden'):
        _check_loader(loader, 'validation')


def test_actual_good_validation_mask_preserves_empty_foreground_policy(source):
    dataset = source.dataset('validation')
    good = next(i for i, (sample, _) in enumerate(dataset.records) if sample.label == 'normal')
    raw = dataset[good]
    parts = MockMaskedLoss().components(torch.zeros(1, 9, 256, 256), raw['mask'][None], raw['valid_pixels'][None])
    assert parts['active_foreground_classes'] == 0 and parts['foreground_dice_loss'] == 0


def test_cpu_amp_is_explicitly_rejected_before_forward(source):
    model = build_mock_baseline()
    with torch.autocast('cpu', dtype=torch.bfloat16), pytest.raises(ValueError, match='AMP disabled'):
        validate_one_epoch(model, make_mock_dataloader(source.dataset('validation')), MockMaskedLoss(), max_batches=1)


@pytest.mark.parametrize('limit', [0, -1, True])
def test_invalid_batch_limit_rejected_before_forward(source, limit):
    with pytest.raises(ValueError, match='batch limit'):
        validate_one_epoch(build_mock_baseline(), make_mock_dataloader(source.dataset('validation')),
                           MockMaskedLoss(), max_batches=limit)


def test_required_eager_cuda_fp32_one_batch_training():
    result = subprocess.run([str(ROOT / '.venv-gpu/Scripts/python.exe'),
        str(ROOT / 'scripts/check_mock_training_loop.py'), '--device', 'cuda'],
        capture_output=True, text=True, check=True, timeout=240)
    values = json.loads(result.stdout)
    assert values['passed'] and values['backend'] == 'eager_pytorch'
    assert values['train']['optimizer_steps'] == 1 and values['train']['finite_gradient_parameter_tensors'] > 0
    assert values['encoder_and_head_updated'] and values['validation_state_unchanged']
    assert values['train_foreground_pixels'] > 0
    assert values['cleanup_to_warmed_baseline'] and values['model_optimizer_references_released']
    assert not any(values[k] for k in ('test_split_used', 'amp_enabled', 'fp16_enabled', 'candidate_created', 'checkpoint_saved'))
    for key in ('allocated_bytes', 'reserved_bytes', 'peak_allocated_bytes', 'peak_reserved_bytes'):
        assert values['memory_after_training_step'][key] > 0

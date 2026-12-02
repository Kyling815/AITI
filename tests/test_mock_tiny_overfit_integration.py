"""Actual fixed tiny TRAIN data/model only; no validation/test selection."""

from pathlib import Path

import pytest
import torch

from backend.app.ai.mock_model_baseline import build_mock_baseline, tensor_sha256
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from backend.app.ai.mock_tiny_overfit import (TinyTrainDataset, select_tiny_samples, assert_tiny_dataset,
    evaluate_tiny_train, train_tiny_epoch, LoggedTinyLoss)
from backend.app.ai.mock_training_loop import build_mock_optimizer

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def source():
    return MockDatasetSource(ROOT / 'Data/Mock_Data')


@pytest.fixture(autouse=True)
def limited_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_actual_deterministic_train_only_selection_and_unchanging_targets(source, monkeypatch):
    def no_partition_factory(*args, **kwargs):
        raise AssertionError('No validation/test partition factory allowed in Phase5')
    monkeypatch.setattr(source, 'dataset', no_partition_factory)
    ids = select_tiny_samples(source)
    dataset = TinyTrainDataset(source, ids)
    assert_tiny_dataset(dataset)
    assert len(ids) == len(set(ids)) == len(dataset) == 4
    assert {r[0].fabric_id for r in dataset.records} == {'fabric_001', 'fabric_002'}
    assert all(r[0].split == 'train' for r in dataset.records)
    first = [dataset[i] for i in range(4)]
    dataset.set_epoch(99)
    for i, raw in enumerate(first):
        other = dataset[i]
        assert raw['image'].equal(other['image']) and raw['mask'].equal(other['mask'])
        assert raw['valid_pixels'].equal(other['valid_pixels']) and not other['augmentation_applied']
    assert sum(bool(raw['is_good']) for raw in first) == 1
    assert {int(raw['class_id']) for raw in first} == {0, 1, 2, 3}


def test_nontrain_id_rejected_using_metadata_only(source):
    ids = list(select_tiny_samples(source))
    ids[0] = next(s.sample_id for s, _ in source.records if s.split != 'train')
    with pytest.raises(ValueError, match='non-TRAIN'):
        TinyTrainDataset(source, ids)


def test_exact_actual_model_phase4_step_eval_scalar_logs_and_frozen_bn(source):
    dataset = TinyTrainDataset(source, select_tiny_samples(source))
    model, criterion = build_mock_baseline(), LoggedTinyLoss()
    optimizer = build_mock_optimizer(model)
    initial, visuals = evaluate_tiny_train(model, dataset, device='cpu', include_predictions=True)
    assert len(visuals) == 4 and initial['metrics']['valid_pixels'] == 4 * 256 * 192
    before = {k: tensor_sha256(v) for k, v in model.state_dict().items()}
    result = train_tiny_epoch(model, dataset, criterion, optimizer, device='cpu', epoch=1)
    assert result['optimizer_steps'] == result['batches'] == 4
    assert result['finite_gradient_parameter_tensors'] == 92
    assert result['loss'] == pytest.approx(0.5 * result['cross_entropy'] + 0.5 * result['foreground_dice_loss'])
    assert [g['lr'] for g in optimizer.param_groups] == [3e-5, 3e-4]
    assert tensor_sha256(model.encoder.conv1.weight) != before['encoder.conv1.weight']
    assert tensor_sha256(model.head.weight) != before['head.weight']
    assert all(tensor_sha256(v) == before[k] for k, v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k)
    first, _ = evaluate_tiny_train(model, dataset, device='cpu')
    second, _ = evaluate_tiny_train(model, dataset, device='cpu')
    assert first == second
    assert all(p.grad is None for p in model.parameters()) and not model.training


def test_tiny_dataset_mutation_or_augmentation_refused(source):
    dataset = TinyTrainDataset(source, select_tiny_samples(source))
    dataset.partition = 'validation'  # Metadata poison only; no held-out images read.
    with pytest.raises(ValueError):
        assert_tiny_dataset(dataset)


def test_duplicate_ids_refused(source):
    ids = select_tiny_samples(source)
    with pytest.raises(ValueError):
        TinyTrainDataset(source, (ids[0],) * 4)

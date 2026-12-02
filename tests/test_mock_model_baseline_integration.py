"""Dedicated actual-data/model CPU integration + required .venv-gpu suite."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from backend.app.ai.mock_model_baseline import _seal_loader_batch, build_mock_baseline, capture_baseline_batch, forward_mock_baseline
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource, make_mock_dataloader
from backend.app.core.mock_segmentation_data import MockPreprocessingConfig
from backend.app.services.mock_dataset_audit import scoped_files, sha_file
from tests.mock_model_baseline_fixtures import inference_only_cpu, state_hashes

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def repository_source():
    return MockDatasetSource(ROOT / 'Data/Mock_Data')


@pytest.fixture(scope='module')
def actual_model():
    return build_mock_baseline()


@pytest.mark.parametrize('partition,expected', [('train', 172), ('validation', 38), ('test', 40)])
def test_actual_partition_loader_cpu_forward_determinism_and_preserved_valid_region(repository_source, actual_model, partition, expected):
    dataset = repository_source.dataset(partition)
    assert len(dataset) == expected
    batch = capture_baseline_batch(dataset)
    before = state_hashes(actual_model)
    first = forward_mock_baseline(actual_model, batch)
    second = forward_mock_baseline(actual_model, batch)
    assert batch.image.shape == (1, 3, 256, 256) and batch.image.dtype == torch.float32
    assert first.logits.shape == (1, 9, 256, 256) and torch.isfinite(first.logits).all()
    assert first.logits.equal(second.logits) and first.valid_pixels.equal(batch.valid_pixels)
    assert first.mask.equal(batch.mask) and int(first.valid_pixels.sum()) > 0
    assert state_hashes(actual_model) == before and all(p.grad is None for p in actual_model.parameters())


def test_actual_loader_both_fabrics_good_defect_and_no_source_writes(repository_source, actual_model):
    root = repository_source.root
    before = {p.relative_to(root).as_posix(): sha_file(p) for p in scoped_files(root)}
    covered = set()
    for raw in make_mock_dataloader(repository_source.dataset('validation')):
        key = (raw['fabric_id'][0], bool(raw['is_good'][0]))
        if key in covered:
            continue
        batch = _seal_loader_batch(raw, repository_source.split_sha256)
        output = forward_mock_baseline(actual_model, batch)
        assert torch.isfinite(output.logits).all() and output.valid_pixels.equal(batch.valid_pixels)
        assert set(output.mask.unique().tolist()) == ({0} if key[1] else {0, int(raw['class_id'][0])})
        covered.add(key)
        if len(covered) == 4:
            break
    assert covered == {('fabric_001', True), ('fabric_001', False), ('fabric_002', True), ('fabric_002', False)}
    assert before == {p.relative_to(root).as_posix(): sha_file(p) for p in scoped_files(root)}


def test_actual_loader_double_normalization_and_nonbaseline_size_rejected(repository_source, actual_model):
    batch = capture_baseline_batch(repository_source.dataset('validation'))
    double = replace(batch, image=(batch.image - actual_model.rgb_mean) / actual_model.rgb_std)
    with pytest.raises(ValueError, match='normalization'):
        forward_mock_baseline(actual_model, double)
    with pytest.raises(ValueError, match='256'):
        capture_baseline_batch(repository_source.dataset('validation', MockPreprocessingConfig(image_size=512)))


def test_actual_model_cpu_strict_state_dict_roundtrip_only_in_temp(repository_source, actual_model, tmp_path):
    batch = capture_baseline_batch(repository_source.dataset('validation'))
    path = tmp_path / 'UNTRAINED_software_state.pt'
    torch.save(actual_model.state_dict(), path)
    restored = build_mock_baseline(seed=99)
    restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    assert forward_mock_baseline(actual_model, batch).logits.equal(forward_mock_baseline(restored, batch).logits)
    assert state_hashes(restored) == state_hashes(actual_model)


def test_cpu_cli_actual_loader_no_training_arguments_or_persistent_candidate():
    command = [sys.executable, str(ROOT / 'scripts/check_mock_model_baseline.py')]
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)
    report = json.loads(result.stdout)
    assert report['input_shape'] == [1, 3, 256, 256] and report['output_shape'] == [1, 9, 256, 256]
    assert report['normalization_count'] == 1 and report['state_dict_roundtrip_bitwise_equal']
    assert not report['training_started'] and not report['candidate_created'] and not report['artifacts_persisted']
    assert all(value is None for value in report['model_metrics'].values())
    invalid = subprocess.run(command + ['--train'], capture_output=True, text=True, timeout=30)
    assert invalid.returncode != 0


def test_required_actual_eager_cuda_in_gpu_environment_not_torchscript():
    python = ROOT / '.venv-gpu/Scripts/python.exe'
    assert python.is_file(), 'Reviewed GPU environment missing: required CUDA integration must not silently skip'
    result = subprocess.run([str(python), str(ROOT / 'tests/mock_model_cuda_suite.py')],
        capture_output=True, text=True, check=True, timeout=180)
    report = json.loads(result.stdout)
    assert report['passed'] and report['tests_run'] == 5 and report['skipped'] == 0
    assert not report['failures'] and not report['errors']
    evidence = report['observations']
    assert evidence['backend'] == 'eager_pytorch' and evidence['batch_size'] == 1 and evidence['dtype'] == 'float32'
    assert evidence['cuda_strict_state_dict_roundtrip_bitwise_equal'] and evidence['raw_logits_equal_head_output']
    assert evidence['all_anomaly_parameter_buffer_storages_independent'] and evidence['cleanup_verified']
    assert evidence['state_unchanged_and_all_grads_none'] and not evidence['batch_4_tested']
    assert not report['training_started'] and not report['phase4_started'] and not report['torchscript_used'] and not report['fp16_enabled']

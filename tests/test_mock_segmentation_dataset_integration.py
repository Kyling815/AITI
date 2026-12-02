"""Read-only repository checks; mutation/CLI failure tests only in TEMP."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from backend.app.ai.mock_segmentation_dataset import MockDatasetSource, make_mock_dataloader
from backend.app.core.mock_segmentation_data import MockPreprocessingConfig
from backend.app.services.mock_dataset_audit import audit_mock, scoped_files, sha_file, write_canonical
from backend.app.services.mock_dataset_split import prepare_split, publish_split
from tests.mock_dataset_split_fixtures import make_split_mock

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def source(tmp_path):
    root = make_split_mock(tmp_path / 'Mock_Data', groups=3)
    write_canonical(root, audit_mock(root))
    publish_split(root, prepare_split(root))
    return MockDatasetSource(root)


@pytest.fixture(scope='module')
def repository_source():
    return MockDatasetSource(ROOT / 'Data/Mock_Data')


def snapshot(root):
    return {p.relative_to(root).as_posix(): sha_file(p) for p in scoped_files(root)}


def test_all_250_repository_samples_class_mapping_alignment_good_masks_and_no_writes(repository_source):
    source = repository_source
    before = snapshot(source.root)
    ids = set()
    for partition, expected in [('train', 172), ('validation', 38), ('test', 40)]:
        dataset = source.dataset(partition)
        assert len(dataset) == expected
        for item in dataset:
            assert item['sample_id'] not in ids
            ids.add(item['sample_id'])
            assert item['image'].shape == (3, 256, 256) and item['mask'].shape == (256, 256)
            assert torch.isfinite(item['image']).all()
            labels = set(item['mask'].unique().tolist())
            assert labels == ({0} if item['is_good'] else {0, item['class_id']})
            assert item['geometry']['resized_hw'] == (192, 256)
            assert item['augmentation_applied'] == (partition == 'train')
            assert item['mock_data'] and not item['production_approved']
    assert len(ids) == 250 and snapshot(source.root) == before


def test_repository_validation_test_repeatable_512_optional(repository_source):
    for partition in ('validation', 'test'):
        dataset = repository_source.dataset(partition, MockPreprocessingConfig(image_size=512))
        first = dataset[0]
        dataset.set_epoch(9)
        second = dataset[0]
        assert first['image'].shape == (3, 512, 512)
        assert first['image'].equal(second['image']) and first['mask'].equal(second['mask'])
        assert first['geometry']['resized_hw'] == (384, 512)


def test_loader_batch_contract_reproducible_train_order_and_stable_evaluation(source):
    for partition in ('train', 'validation', 'test'):
        dataset = source.dataset(partition)
        a = list(make_mock_dataloader(dataset, batch_size=2))
        b = list(make_mock_dataloader(dataset, batch_size=2))
        assert [sid for batch in a for sid in batch['sample_id']] == [sid for batch in b for sid in batch['sample_id']]
        assert a[0]['image'].equal(b[0]['image'])
        assert a[0]['image'].shape == (2, 3, 256, 256) and a[0]['mask'].shape == (2, 256, 256)
        assert a[0]['valid_pixels'].dtype == torch.bool
        dataset.set_epoch(1)
        c = list(make_mock_dataloader(dataset, batch_size=2))
        if partition != 'train':
            assert a[0]['image'].equal(c[0]['image'])
            assert a[0]['sample_id'] == c[0]['sample_id']


def test_worker_spawn_matches_single_worker_and_receives_epoch_state(source):
    dataset = source.dataset('train')
    dataset.set_epoch(2)
    expected = list(make_mock_dataloader(dataset, batch_size=4, num_workers=0))
    actual = list(make_mock_dataloader(dataset, batch_size=4, num_workers=1))
    assert len(expected) == len(actual)
    for a, b in zip(expected, actual):
        assert a['sample_id'] == b['sample_id'] and a['image'].equal(b['image']) and a['mask'].equal(b['mask'])


@pytest.mark.parametrize('kind', ['image', 'mask', 'source', 'split', 'manifest'])
def test_changed_data_or_manifests_fail_closed_in_temp(source, kind):
    sample, ancestor = next(r for r in source.records if r[0].label == 'defect')
    dataset = source.dataset(sample.split)
    index = next(i for i, row in enumerate(dataset.records) if row[0].sample_id == sample.sample_id)
    if kind in ('image', 'mask', 'source'):
        relative = {'image': sample.image_path, 'mask': sample.mask_path, 'source': ancestor}[kind]
        target = source.root / relative
        with Image.open(target) as original:
            pixels = np.asarray(original).copy()
        pixels[0, 0] = 128
        Image.fromarray(pixels).save(target)
        with pytest.raises(ValueError, match='checksum'):
            dataset[index]
    else:
        target = source.root / ('metadata/mock_split_v1.json' if kind == 'split' else 'metadata/mock_supervised_manifest_v1.csv')
        target.write_bytes(target.read_bytes() + b'\n')
        with pytest.raises(ValueError):
            MockDatasetSource(source.root)


def test_missing_split_never_creates_it(tmp_path):
    root = make_split_mock(tmp_path / 'Mock_Data', groups=3)
    write_canonical(root, audit_mock(root))
    with pytest.raises(ValueError, match='Missing'):
        MockDatasetSource(root)
    assert not (root / 'metadata/mock_split_v1.json').exists()


def test_split_hash_binds_exact_verified_snapshot_not_a_later_file(source, monkeypatch):
    def changed_after_verification(root):
        target = root / 'metadata/mock_split_v1.json'
        target.write_bytes(target.read_bytes() + b'\n')
        return source.split
    monkeypatch.setattr('backend.app.ai.mock_segmentation_dataset.verify_existing', changed_after_verification)
    with pytest.raises(ValueError, match='provenance'):
        MockDatasetSource(source.root)


@pytest.mark.parametrize('kwargs', [{'batch_size': 0}, {'batch_size': True}, {'batch_size': 8}, {'num_workers': -1}, {'num_workers': 3}])
def test_invalid_loader_request(source, kwargs):
    with pytest.raises(ValueError):
        make_mock_dataloader(source.dataset('train'), **kwargs)
    with pytest.raises(ValueError):
        source.dataset('historical_locked')
    with pytest.raises(ValueError):
        source.dataset('train').set_epoch(True)


def test_cli_smoke_in_temp_only_no_training_or_writes(source):
    before = snapshot(source.root)
    command = [sys.executable, str(ROOT / 'scripts/check_mock_dataloader.py'), '--root', str(source.root), '--batch-size', '2']
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=90)
    report = json.loads(result.stdout)
    assert report['label'] == 'MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT' and report['disclaimer'] == 'NOT PRODUCTION EVIDENCE'
    assert not report['training_started'] and not report['masks_written'] and not report['production_approved']
    assert all(v is None for v in report['model_metrics'].values())
    assert not report['partitions']['test']['augmentation_enabled']
    assert snapshot(source.root) == before
    failed = subprocess.run(command + ['--train'], capture_output=True, text=True, timeout=30)
    assert failed.returncode != 0

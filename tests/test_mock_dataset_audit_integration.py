import json
from pathlib import Path
import subprocess
import sys

import pytest

from backend.app.services.mock_dataset_audit import CLASSES, audit_mock, scoped_files, sha_file
from tests.mock_dataset_audit_fixtures import make_mock

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def report():
    mock = ROOT / 'Data/Mock_Data'
    before = {p.relative_to(mock).as_posix(): sha_file(p) for p in scoped_files(mock)}
    result = audit_mock(mock)
    assert before == {p.relative_to(mock).as_posix(): sha_file(p) for p in scoped_files(mock)}
    return result


def test_repository_actual_canonical_counts_and_coverage(report):
    assert not report['errors']
    assert report['source_files'] == 563 and report['raster_files'] == 557
    assert report['canonical_sample_count'] == 250
    assert report['canonical_good'] == 130 and report['canonical_defects'] == 120
    assert report['per_fabric']['fabric_001']['images'] == 121
    assert report['per_fabric']['fabric_002']['images'] == 129
    assert all(set(v['classes']) == set(CLASSES) for v in report['per_fabric'].values())
    assert report['canonical_source_groups'] == 62


def test_all_masks_good_absence_and_pairing(report):
    assert report['mask_pairs']['all'] == report['mask_pairs']['valid_binary_geometry'] == 140
    assert report['mask_pairs']['canonical'] == 120
    assert len({r['mask_path'] for r in report['canonical_rows'] if r['mask_path']}) == 120
    assert all(not r['mask_path'] and r['class_id'] == 0 for r in report['canonical_rows'] if r['is_good'])
    assert not report['orphaned_images_masks'] and not report['unreadable_rasters']


def test_only_mock_scope_no_split_training_or_production_evidence(report):
    assert report['label'] == 'MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT'
    assert report['disclaimer'] == 'NOT PRODUCTION EVIDENCE'
    for key in ('split_created', 'training_started', 'masks_written', 'thresholds_tuned', 'production_approved', 'next_phase_started'):
        assert report[key] is False
    assert all(v is None for v in report['model_metrics'].values())
    assert len(report['legacy_rows_excluded']) == 100
    assert all(not Path(r['image_path']).is_absolute() and not r['image_path'].startswith('..') for r in report['canonical_rows'])
    assert report['duplicate_raster_groups_count'] and report['source_reuse']


def test_cli_temp_publish_then_idempotent_and_fail_closed(tmp_path):
    mock = make_mock(tmp_path / 'Mock_Data')
    command = [sys.executable, str(ROOT / 'scripts/audit_mock_dataset.py'), '--root', str(mock), '--summary']
    first = subprocess.run(command + ['--write-canonical'], capture_output=True, text=True, check=True)
    result = json.loads(first.stdout)
    assert result['canonical_manifest_publication']['action'] == 'CREATED_EXCLUSIVE'
    second = subprocess.run(command + ['--write-canonical'], capture_output=True, text=True, check=True)
    assert json.loads(second.stdout)['canonical_manifest_publication']['action'] == 'EXISTING_IDENTICAL_UNCHANGED'
    missing = subprocess.run(command[:-1] + ['--root', str(tmp_path / 'missing')], capture_output=True, text=True)
    assert missing.returncode == 1 and json.loads(missing.stderr)['status'] == 'ERROR_STOP'

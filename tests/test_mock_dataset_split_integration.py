import json
from pathlib import Path
import subprocess
import sys

import pytest

from backend.app.services.mock_dataset_audit import audit_mock, scoped_files, sha_file, write_canonical
from backend.app.services import mock_dataset_split as split
from tests.mock_dataset_audit_fixtures import make_mock, png
from tests.mock_dataset_split_fixtures import make_split_mock

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def mock(tmp_path):
    root = make_split_mock(tmp_path / 'Mock_Data', groups=3)
    write_canonical(root, audit_mock(root))
    return root


@pytest.fixture(scope='module')
def repository_split():
    mock = ROOT / 'Data/Mock_Data'
    before = {p.relative_to(mock).as_posix(): sha_file(p) for p in scoped_files(mock)}
    result = split.prepare_split(mock)
    assert before == {p.relative_to(mock).as_posix(): sha_file(p) for p in scoped_files(mock)}
    return result


def test_current_repository_counts_lineage_and_class_coverage(repository_split):
    result = repository_split
    assert result['manifest']['samples'] == 250 and len(result['assignments']) == 250
    assert result['source_groups'] == 62 and result['connected_components'] == 8
    assert result['optimization']['examined'] == 6561
    assert sorted(p['images'] for p in result['partitions'].values()) == [38, 40, 172]
    assert all(not p['missing_classes'] for p in result['partitions'].values())
    assert all(not f['missing_classes'] for p in result['partitions'].values() for f in p['per_fabric'].values())
    assert result['input_audit']['canonical_defect_pairs'] == 120
    assert result['input_audit']['mask_pairing_geometry_checks'] == 'PASS_SCOPED_PHASE0_REAUDIT'


def test_repository_all_hashes_and_source_groups_disjoint(repository_split):
    assert all(not values for field in repository_split['checks']['cross_split_overlaps'].values() for values in field.values())
    assert repository_split['legacy_lot_role_overlap']
    assert not repository_split['grouping_policy']['real_capture_provenance_verified']


def test_publish_verify_exclusive_and_idempotent_only_in_temp(mock):
    result = split.prepare_split(mock)
    published = split.publish_split(mock, result)
    path = mock / split.OUTPUT
    before = path.read_bytes()
    assert published['action'] == 'CREATED_EXCLUSIVE'
    assert split.json_bytes(split.verify_existing(mock)) == before
    assert split.publish_split(mock, result)['action'] == 'EXISTING_IDENTICAL_UNCHANGED'
    # Valid JSON with different bytes reaches the immutable-publication guard.
    path.write_bytes(before + b'\n')
    with pytest.raises(FileExistsError):
        split.publish_split(mock, result)
    with pytest.raises(ValueError):
        split.verify_existing(mock)
    assert path.read_bytes() == before + b'\n'


def test_tampered_assignments_never_publish(mock):
    result = split.prepare_split(mock)
    sid = next(iter(result['assignments']))
    result['assignments'][sid] = 'test' if result['assignments'][sid] != 'test' else 'train'
    with pytest.raises(ValueError, match='tampered'):
        split.publish_split(mock, result)
    assert not (mock / split.OUTPUT).exists()


def test_changed_source_or_geometry_stops_without_creating_split(mock):
    result = split.prepare_split(mock)
    row = next(r for r in audit_mock(mock)['canonical_rows'] if r['mask_path'])
    png(mock / row['mask_path'], 0)
    with pytest.raises(ValueError):
        split.publish_split(mock, result)
    assert not (mock / split.OUTPUT).exists()


def test_phase0_manifest_required_not_silently_created(tmp_path):
    root = make_split_mock(tmp_path / 'Mock_Data', groups=3)
    with pytest.raises(ValueError, match='existing Phase 0'):
        split.prepare_split(root)
    assert not (root / split.OUTPUT).exists()


def test_insufficient_components_keep_mask_guard(tmp_path):
    root = make_mock(tmp_path / 'Mock_Data')
    write_canonical(root, audit_mock(root))
    with pytest.raises(ValueError, match='independent'):
        split.prepare_split(root)


def test_cli_temp_only_and_no_training_arguments(mock, tmp_path):
    command = [sys.executable, str(ROOT / 'scripts/prepare_mock_split.py'), '--root', str(mock), '--summary']
    proposed = subprocess.run(command, capture_output=True, text=True, check=True)
    assert not (mock / split.OUTPUT).exists()
    assert json.loads(proposed.stdout)['training_started'] is False
    published = subprocess.run(command + ['--write-split'], capture_output=True, text=True, check=True)
    assert json.loads(published.stdout)['publication']['action'] == 'CREATED_EXCLUSIVE'
    verified = subprocess.run(command + ['--verify-existing'], capture_output=True, text=True, check=True)
    assert json.loads(verified.stdout)['checks']['all_samples_assigned_exactly_once']
    invalid = subprocess.run(command + ['--train'], capture_output=True, text=True)
    assert invalid.returncode != 0
    missing = subprocess.run([sys.executable, str(ROOT / 'scripts/prepare_mock_split.py'), '--root', str(tmp_path / 'missing')], capture_output=True, text=True)
    assert missing.returncode == 1 and json.loads(missing.stderr)['status'] == 'ERROR_STOP_NO_TRAINING'

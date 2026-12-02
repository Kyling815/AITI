"""Read-only repository reconciliation. Counts are inventory, NOT model metrics."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from backend.app.services.training_data_audit import audit, physical_data_files, sha_file

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def result():
    protected = [p for folder in ('Data', 'storage') for p in physical_data_files(ROOT / folder)]
    before = {str(p): sha_file(p) for p in protected}
    report = audit(ROOT)
    assert before == {str(p): sha_file(p) for p in protected}
    yield report


def test_physical_counts_not_manifest_multiplication(result):
    # The same 643-file audited corpus, plus two user-provided archives.
    # Compatibility junctions must not multiply this physical inventory.
    # Mock Phase 0 is allowed to add generated metadata, never source images.
    generated = list(physical_data_files(ROOT / 'Data/Mock_Data/metadata')) if (ROOT / 'Data/Mock_Data/metadata').is_dir() else []
    assert result['file_count'] - len(generated) == 645 and result['raster_files'] == 634
    assert result['extensions']['.zip'] == 2
    assert result['real_capture_inventory']['declared_good_source_files'] == 63
    assert result['real_capture_inventory']['unclassified_ng_image_level_files'] == 14
    assert result['derived_good_rows_declared_real'] == 130
    assert result['package_original_copy_files'] == 63
    assert len(result['canonical_rows']) == 350
    assert not result['missing_canonical_images'] and not result['unreadable_rasters']


def test_new_source_roots_and_legacy_paths_resolve_to_same_files(result):
    mapping = {
        'fabric_synthetic_testset': ROOT / 'Data/Mock_Data/fabric_synthetic_testset',
        'fabrics': ROOT / 'Data/Mock_Data/fabrics',
        'real': ROOT / 'Data/Real_Wanek_Data',
    }
    for name, target in mapping.items():
        assert target.is_dir()
        assert (ROOT / 'Data/raw/Company' / name).resolve() == target.resolve()
    assert all('/raw/Company/' not in Path(row['image']).as_posix() for row in result['canonical_rows'])
    assert all('/Mock_Data/' in Path(row['image']).as_posix() for row in result['canonical_rows'])
    assert 'junction aliases are not traversed' in result['file_inventory_policy']


def test_synthetic_masks_not_real_training_evidence(result):
    assert result['synthetic']['canonical_sample_rows'] == 220
    assert result['synthetic']['normal_rows'] == 80 and result['synthetic']['defect_rows'] == 140
    assert result['masks']['existing_files'] == 140
    assert result['masks']['valid_binary_geometry_pairs'] == 140
    assert result['masks']['real_human_verified_masks'] == 0
    assert not result['enough_real_labels'] and result['supported_real_training_taxonomy'] is None
    assert all(not row['ready_for_training'] for row in result['class_readiness'].values())


def test_metadata_views_reconcile_missing_external_files_and_repeated_rows(result):
    views = {Path(row['path']).name: row for row in result['metadata_views'] if 'extended_dataset_manifests' in row['path']}
    assert views['raw_all.csv']['missing_images'] == 10198
    assert views['company_all.csv']['rows'] == 177
    assert views['company_augmented_reference_candidates.csv']['rows'] == 126
    assert views['company_augmented_reference_candidates.csv']['unique_existing_image_paths'] == 126
    # Namespace aliases must connect raw parents to synthetic descendants.
    assert views['company_all.csv']['source_partition_conflicts']
    assert result['cross_catalog_source_partition_conflicts']
    assert result['curated_source_role_overlap']


def test_provenance_unknown_and_historical_locked_not_fresh(result):
    assert all(v['missing_rows'] == 350 for v in result['capture_group_provenance'].values())
    assert all(not row['source_partition_conflicts'] for row in result['data_manifests'])
    assert any(row['partition'] == 'historical_locked' for row in result['canonical_rows'])
    assert result['duplicate_hash_extra_files'] >= 63
    assert result['bounding_boxes']['bbox_only_records'] == 0
    assert result['bounding_boxes']['synthetic_notes_with_bbox_and_mask'] == 20


def test_runtime_and_governance_unchanged(result):
    assert result['registry_fabric_statuses'] == {'fabric_001': 'INACTIVE', 'fabric_002': 'INACTIVE'}
    assert result['fp16_status'] == 'REJECTED_NO_DEPLOYMENT_FALLBACK'
    assert not result['training_performed'] and not result['production_activation']
    assert not result['dataset_or_split_written'] and not result['next_training_phase_started']
    assert all(value is None for value in result['model_metrics'].values())
    assert result['status'] == 'BLOCKED BY DATA'


def test_cli_summary_and_fail_closed(tmp_path):
    command = [sys.executable, str(ROOT / 'scripts/audit_training_data.py')]
    run = subprocess.run(command + ['--summary'], cwd=ROOT, capture_output=True, text=True, check=True)
    result = json.loads(run.stdout)
    assert result['status'] == 'BLOCKED BY DATA' and 'canonical_rows' not in result
    assert 'pair_details' not in result['masks']
    failed = subprocess.run(command + ['--root', str(tmp_path)], capture_output=True, text=True)
    assert failed.returncode == 1 and json.loads(failed.stderr)['status'] == 'AUDIT_FAILED_STOP'
    assert not list(tmp_path.iterdir())

from copy import deepcopy
import random

import pytest

from backend.app.services import mock_dataset_split as split
from tests.mock_dataset_split_fixtures import metadata_rows


def propose(rows=None, seed=42):
    return split.propose_split(rows or metadata_rows(), manifest_sha256='1' * 64, source_inventory_sha256='2' * 64, seed=seed)


def test_same_seed_and_shuffled_input_produce_identical_bytes():
    rows = metadata_rows()
    first = propose(rows)
    random.Random(123).shuffle(rows)
    assert split.json_bytes(first) == split.json_bytes(propose(rows))
    assert first['seed'] == 42 and propose(rows, seed=43)['seed'] == 43


def test_mask_templates_merge_cross_fabric_sources_transitively():
    rows = metadata_rows()
    groups = split.connected_groups(rows)
    assert len(groups) == 5
    assert all(len(g['rows']) == 18 for g in groups)
    assert all(len({r['fabric_id'] for r in g['rows']}) == 2 for g in groups)
    assert all(len({r['source_group'] for r in g['rows']}) == 2 for g in groups)


def test_identical_images_and_cross_role_content_hashes_join_components():
    rows = metadata_rows()
    good = [r for r in rows if r['class_id'] == 0 and r['fabric_id'] == 'fabric_001']
    good[1]['image_sha256'] = good[0]['image_sha256']
    assert len(split.connected_groups(rows)) == 4
    other = next(r for r in rows if r['sample_id'] == 'fabric_001_2_1')
    other['mask_sha256'] = good[0]['image_sha256']
    assert len(split.connected_groups(rows)) == 3


def test_source_hash_reuse_is_not_namespace_separated_by_fabric():
    rows = metadata_rows()
    a = next(r for r in rows if r['sample_id'] == 'fabric_001_0_0')
    # A defect retains its mask link to component 1 while its source joins 0.
    b = next(r for r in rows if r['sample_id'] == 'fabric_002_1_1')
    b['source_sha256'] = a['source_sha256']
    b['source_group'] = a['source_group']
    assert len(split.connected_groups(rows)) == 4


def test_all_content_and_source_overlaps_are_empty_and_coverage_explicit():
    result = propose()
    assert result['checks']['all_samples_assigned_exactly_once']
    assert all(not overlaps for pairs in result['checks']['cross_split_overlaps'].values() for overlaps in pairs.values())
    assert sum(p['images'] for p in result['partitions'].values()) == 90
    for part in result['partitions'].values():
        assert not part['missing_classes']
        assert all(v['images'] > 0 and not v['missing_classes'] for v in part['per_fabric'].values())
    assert result['legacy_lot_role_overlap']['train/test'] == ['lot_001']
    assert not result['grouping_policy']['real_capture_provenance_verified']


@pytest.mark.parametrize('key,value', [('class_id', 9), ('class_name', 'invented'), ('is_good', False),
    ('mock_data', False), ('production_approved', True), ('origin', 'real'),
    ('source_group', ''), ('source_sha256', 'missing'), ('image_sha256', 'bad'),
    ('image_path', '../Real_Wanek_Data/a.png'), ('source_image_path', 'C:/outside.png'),
    ('mask_path', 'invented_good_mask.png')])
def test_invalid_or_out_of_scope_rows_are_rejected(key, value):
    rows = metadata_rows()
    rows[0][key] = value
    with pytest.raises(ValueError):
        propose(rows)


def test_bad_mask_pair_and_duplicate_sample_id_are_rejected():
    rows = metadata_rows()
    rows[1]['mask_path'] = 'fabrics/fabric_001/masks/wrong_mask.png'
    with pytest.raises(ValueError, match='mask'):
        propose(rows)
    rows = metadata_rows()
    rows[1]['sample_id'] = rows[0]['sample_id']
    with pytest.raises(ValueError, match='sample_id'):
        propose(rows)


@pytest.mark.parametrize('seed', [True, -1, 2**32, 1.5])
def test_invalid_seed_rejected(seed):
    with pytest.raises(ValueError, match='Seed'):
        propose(seed=seed)


@pytest.mark.parametrize('groups', [1, 2, 11])
def test_infeasible_or_out_of_bound_groups_do_not_use_random_fallback(groups):
    with pytest.raises(ValueError, match='components'):
        propose(metadata_rows(groups))


def test_all_training_classes_are_a_hard_constraint():
    rows = [r for r in metadata_rows(3) if int(r['sample_id'].split('_')[-2]) == r['class_id'] % 3]
    with pytest.raises(ValueError, match='No disjoint'):
        propose(rows)


def test_validation_test_coverage_gaps_are_reported_not_fabricated():
    rows = [r for r in metadata_rows(4) if r['class_id'] != 7 or '_0_7' in r['sample_id']]
    result = propose(rows)
    assert result['status'] == 'SPLIT_READY_WITH_COVERAGE_WARNINGS'
    assert not result['partitions']['train']['missing_classes']
    assert 'stain_or_oil' in result['partitions']['validation']['missing_classes']
    assert 'stain_or_oil' in result['partitions']['test']['missing_classes']


@pytest.mark.parametrize('change', ['extra', 'missing', 'bad_name', 'leak'])
def test_assignment_tamper_and_known_source_leak_fail(change):
    rows = metadata_rows()
    assignments = deepcopy(propose(rows)['assignments'])
    sid = rows[0]['sample_id']
    if change == 'extra':
        assignments['not_a_sample'] = 'train'
    elif change == 'missing':
        assignments.pop(sid)
    elif change == 'bad_name':
        assignments[sid] = 'fresh_locked_test'
    else:
        assignments[sid] = 'test' if assignments[sid] != 'test' else 'validation'
    with pytest.raises(ValueError):
        split.check_assignments(rows, assignments)


def test_no_training_augmentation_model_metrics_or_activation():
    result = propose()
    for key in ('augmentation_applied', 'masks_written', 'training_started', 'thresholds_tuned',
                'production_approved', 'fresh_locked_test', 'next_phase_started'):
        assert result[key] is False
    assert all(v is None for v in result['model_metrics'].values())
    assert result['label'] == 'MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT'
    assert result['disclaimer'] == 'NOT PRODUCTION EVIDENCE'

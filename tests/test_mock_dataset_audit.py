import csv

import pytest

from backend.app.services import mock_dataset_audit as audit
from tests.mock_dataset_audit_fixtures import make_mock, png, write_csv


@pytest.fixture
def mock(tmp_path):
    return make_mock(tmp_path / 'Mock_Data')


def alter_row(root, field, value, index=1):
    path = root / 'fabrics/fabric_001/manifest.csv'
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    rows[index][field] = value
    write_csv(path, rows)


def test_exact_nine_class_taxonomy_and_semantic_mapping(mock):
    report = audit.audit_mock(mock)
    assert not report['errors']
    assert report['canonical_sample_count'] == 18
    assert report['canonical_good'] == 2 and report['canonical_defects'] == 16
    assert list(report['taxonomy'].values()) == list(audit.CLASSES)
    assert [r['class_id'] for r in report['canonical_rows'][:9]] == list(range(9))
    assert report['mask_pairs']['all'] == 18
    assert not report['mask_pairs']['source_mask_values_are_multiclass_ids']
    assert all(not r['mask_path'] for r in report['canonical_rows'] if r['is_good'])
    assert not report['mask_pairs']['good_masks_generated']
    assert not list(mock.rglob('*/masks/good/*'))


@pytest.mark.parametrize('field,value', [
    ('file_path', '../../../../../outside.png'),
    ('file_path', 'missing.png'), ('quality', 'BAD'), ('defect_category', 'invented_class'),
    ('mask_path', ''), ('source_image', '../outside.png'), ('source_image', 'missing.png'),
    ('notes', ''), ('file_path', 'images/good/lot_001/fabric_001_good.png'),
])
def test_invalid_declarations_block_publication(mock, field, value):
    alter_row(mock, field, value)
    report = audit.audit_mock(mock)
    assert report['errors'] and not report['canonical_candidate_valid']
    with pytest.raises(ValueError):
        audit.write_canonical(mock, report)
    assert not (mock / 'metadata').exists()


def test_absolute_outside_path_rejected_before_read(mock, tmp_path):
    outside = tmp_path / 'outside.png'
    outside.write_bytes(b'must not open this file')
    alter_row(mock, 'file_path', str(outside))
    report = audit.audit_mock(mock)
    assert any('relative mock path' in e['detail'] for e in report['errors'])
    assert all('outside.png' not in item['path'] for item in report['inventory'])


@pytest.mark.parametrize('case', ['corrupt_image', 'corrupt_mask', 'mask_size', 'mask_ids', 'empty_mask'])
def test_unreadable_or_invalid_mask_geometry_blocks(mock, case):
    base = mock / 'fabrics/fabric_001'
    image = base / 'images/defect/broken_or_loose_yarn/fabric_001_broken_or_loose_yarn.png'
    mask = base / 'masks/defect/broken_or_loose_yarn/fabric_001_broken_or_loose_yarn_mask.png'
    if case == 'corrupt_image':
        image.write_bytes(b'broken')
    elif case == 'corrupt_mask':
        mask.write_bytes(b'broken')
    else:
        from PIL import Image
        if case == 'mask_size':
            Image.new('L', (4, 4), 255).save(mask)
        elif case == 'mask_ids':
            Image.new('L', (8, 8), 1).save(mask)
        else:
            Image.new('L', (8, 8), 0).save(mask)
    assert audit.audit_mock(mock)['errors']


def test_good_mask_is_never_silently_accepted(mock):
    png(mock / 'fabrics/fabric_001/masks/good/extra_mask.png', mask=True)
    report = audit.audit_mock(mock)
    assert any(e['code'] == 'UNEXPECTED_GOOD_MASK_FILES' for e in report['errors'])


def test_contact_legacy_and_originals_excluded_from_canonical(mock):
    report = audit.audit_mock(mock)
    assert len(report['legacy_rows_excluded']) == 4
    assert report['roles']['contact_sheet'] == 1 and report['roles']['original_copy'] == 2
    assert all(r['image_path'].startswith('fabrics/') for r in report['canonical_rows'])
    assert 'legacy_unmapped_label' not in report['taxonomy'].values()
    assert report['canonical_source_groups'] == 2 and report['source_reuse']
    assert report['shared_derivation_templates']
    assert not report['capture_lot_provenance_verified']


def test_orphan_mask_is_not_ignored(mock):
    png(mock / 'fabrics/fabric_001/masks/defect/extra.png', mask=True)
    report = audit.audit_mock(mock)
    assert report['orphaned_images_masks']


def test_duplicate_references_not_deduplicated_silently(mock):
    path = mock / 'fabrics/fabric_001/manifest.csv'
    rows = audit.csv_rows(path)
    write_csv(path, rows + [rows[1]])
    report = audit.audit_mock(mock)
    assert any(e['code'] == 'DUPLICATE_CANONICAL_PAIR_REFERENCE' for e in report['errors'])


def test_identical_images_with_conflicting_labels_block(mock):
    base = mock / 'fabrics/fabric_001/images'
    first = base / 'good/lot_001/fabric_001_good.png'
    second = base / 'defect/broken_or_loose_yarn/fabric_001_broken_or_loose_yarn.png'
    second.write_bytes(first.read_bytes())
    report = audit.audit_mock(mock)
    assert report['conflicting_image_label_groups']


def test_reparse_point_rejected(mock, monkeypatch):
    alias = mock / 'alias'
    alias.mkdir()
    real = audit.is_link
    monkeypatch.setattr(audit, 'is_link', lambda p: True if p == alias else real(p))
    with pytest.raises(ValueError, match='reparse'):
        audit.audit_mock(mock)


def test_writer_deterministic_exclusive_and_idempotent(mock):
    report = audit.audit_mock(mock)
    result = audit.write_canonical(mock, report)
    path = mock / audit.OUTPUT
    before = path.read_bytes()
    assert result['action'] == 'CREATED_EXCLUSIVE'
    second = audit.audit_mock(mock)
    assert second['generated_metadata_files'] == 1 and second['canonical_sample_count'] == 18
    assert audit.write_canonical(mock, second)['action'] == 'EXISTING_IDENTICAL_UNCHANGED'
    assert path.read_bytes() == before
    path.write_bytes(before + b'corruption')
    with pytest.raises(ValueError):
        audit.write_canonical(mock, audit.audit_mock(mock))
    assert path.read_bytes() == before + b'corruption'


def test_changed_input_invalidates_old_audit(mock):
    report = audit.audit_mock(mock)
    png(mock / report['canonical_rows'][0]['image_path'], 250)
    with pytest.raises(ValueError, match='Stale'):
        audit.write_canonical(mock, report)
    assert not (mock / 'metadata').exists()


def test_missing_root_is_not_created(tmp_path):
    with pytest.raises(ValueError):
        audit.audit_mock(tmp_path / 'missing')
    assert not list(tmp_path.iterdir())

"""Structural checks use TEMP fixtures, never real annotation evidence."""

import json
import sqlite3
import stat
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from backend.app.services import training_data_audit as audit


def test_physical_inventory_skips_reparse_directories(tmp_path, monkeypatch):
    physical, alias = tmp_path / 'physical', tmp_path / 'legacy_alias'
    physical.mkdir()
    alias.mkdir()
    (physical / 'sample.txt').write_text('TEMP structural fixture only')
    (alias / 'duplicate.txt').write_text('must not enter inventory')
    original = type(alias).lstat
    def attributes(path, *args, **kwargs):
        if path == alias:
            return SimpleNamespace(st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(type(alias), 'lstat', attributes)
    assert list(audit.physical_data_files(tmp_path)) == [physical / 'sample.txt']


def pair(tmp_path, values, *, size=(4, 4), mode=None):
    image, mask = tmp_path / 'image.png', tmp_path / 'mask.png'
    Image.new('RGB', size).save(image)
    Image.fromarray(np.asarray(values, dtype=np.uint8), mode=mode).save(mask)
    return image, mask


@pytest.mark.parametrize('kind,expected', [
    ('binary', True), ('empty', False), ('class_ids', False),
    ('rgb', False), ('wrong_size', False), ('corrupt', False),
])
def test_mask_structure_not_semantic_evidence(tmp_path, kind, expected):
    values = np.zeros((4, 4), dtype=np.uint8)
    values[0, 0] = 255
    if kind == 'empty':
        values[:] = 0
    elif kind == 'class_ids':
        values[0, 0] = 1
    elif kind == 'rgb':
        values = np.repeat(values[..., None], 3, axis=2)
    elif kind == 'wrong_size':
        values = values[:2]
    image, mask = pair(tmp_path, values)
    if kind == 'corrupt':
        mask.write_bytes(b'not an image')
    result = audit.mask_pair_info(image, mask)
    assert result['valid_binary_geometry'] is expected
    assert not result.get('human_accuracy_verified', False)


def test_missing_mask_is_not_synthesized(tmp_path):
    result = audit.mask_pair_info(tmp_path / 'missing.png', tmp_path / 'missing_mask.png')
    assert not result['valid_binary_geometry']
    assert not list(tmp_path.iterdir())


def test_image_metadata_and_corruption(tmp_path):
    path = tmp_path / 'good.png'
    Image.new('RGB', (7, 5)).save(path)
    result = audit.image_info(path)
    assert result['readable'] and (result['width'], result['height']) == (7, 5)
    path.write_bytes(b'bad')
    assert not audit.image_info(path)['readable']


def test_bounded_manifest_path_rejects_escape(tmp_path):
    with pytest.raises(ValueError, match='escapes'):
        audit.member(tmp_path, '../outside.png', bounded=True)
    assert audit.member(tmp_path, 'inside.png', bounded=True) == tmp_path / 'inside.png'
    assert audit.member(tmp_path, '') is None


def test_source_ancestry_groups_case_insensitively_but_not_by_patch_name():
    rows = [dict(fabric='A', source='Capture.JPG', partition='development'),
            dict(fabric='A', source='capture.jpg', partition='validation'),
            dict(fabric='B', source='capture.jpg', partition='historical_locked')]
    result = audit.source_leaks(rows)
    assert len(result) == 1 and result[0]['rows'] == 2


@pytest.mark.parametrize('field', ['roll_id', 'lot_id', 'camera_id'])
def test_missing_group_ids_are_unknown_not_leak_free(field):
    result = audit.group_leaks([dict(fabric='A', lot='lot_001', partition='development')], field)
    assert result['status'] == 'UNVERIFIED_MISSING_CAPTURE_METADATA'
    assert result['checked_conflicts'] is None


def test_declared_group_overlap_detected():
    rows = [dict(fabric='A', roll_id='r1', partition=role) for role in ('development', 'validation')]
    assert audit.group_leaks(rows, 'roll_id')['status'] == 'CONFLICTS'
    assert audit.group_leaks(rows[:1], 'roll_id')['status'] == 'NO_DECLARED_ID_OVERLAP'


def test_bbox_syntax_does_not_certify_human_ground_truth(tmp_path):
    (tmp_path / 'annotations.json').write_text(json.dumps({'annotations': [
        {'bbox': [1, 2, 3, 4]}, {'bbox': [1, 2, 3, 4], 'segmentation': [[1, 2, 3, 4, 5, 6]]}]}))
    (tmp_path / 'voc.xml').write_text('<annotation><object><bndbox><xmin>1</xmin></bndbox></object></annotation>')
    labels = tmp_path / 'labels'
    labels.mkdir()
    (labels / 'yolo.txt').write_text('0 0.5 0.5 0.1 0.1\n')
    (tmp_path / 'notes.txt').write_text('bbox=1,2,3,4')
    result = audit.bbox_inventory(tmp_path)
    assert result['recognized_bbox_records'] == 4 and result['bbox_only_records'] == 3
    assert result['human_verified_bbox_only_records'] == 0


def test_invalid_annotation_json_reported(tmp_path):
    (tmp_path / 'bad.json').write_text('{')
    assert len(audit.bbox_inventory(tmp_path)['parse_errors']) == 1


def test_database_read_only_predictions_are_not_ground_truth(tmp_path):
    path = tmp_path / 'app.db'
    with sqlite3.connect(path) as connection:
        connection.execute('CREATE TABLE detected_defects (x INTEGER, label TEXT)')
        connection.execute("INSERT INTO detected_defects VALUES (1, 'scratch')")
    before = audit.sha_file(path)
    result = audit.database_annotation_inventory(path)
    assert result['table_counts']['detected_defects'] == 1
    assert not result['human_pixel_annotation_schema_found']
    assert audit.sha_file(path) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ['app.db']


def test_missing_data_stops_without_creating_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        audit.audit(tmp_path)
    assert not list(tmp_path.iterdir())

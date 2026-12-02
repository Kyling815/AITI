"""Tiny TEMP mock structural fixtures, not model-quality/production evidence."""

import csv
import json

import numpy as np
from PIL import Image

from backend.app.services.mock_dataset_audit import CLASSES, FABRICS


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def png(path, value=20, *, mask=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.full((8, 8), value, dtype=np.uint8)
    if mask:
        pixels[:] = 0
        pixels[2:4, 3:5] = 255
    Image.fromarray(pixels).save(path)


def make_mock(root):
    legacy = []
    for index, (fabric, source_name) in enumerate(FABRICS.items()):
        package = root / 'fabric_synthetic_testset' / source_name
        source = f'original_{index}.png'
        png(package / 'original' / source, 20 + index)
        rows = []
        for class_id, name in enumerate(CLASSES):
            good = class_id == 0
            image = f'images/good/lot_001/{fabric}_good.png' if good else f'images/defect/{name}/{fabric}_{name}.png'
            mask = '' if good else f'masks/defect/{name}/{fabric}_{name}_mask.png'
            base = root / 'fabrics' / fabric
            png(base / image, 30 + index * 50 + class_id)
            if mask:
                png(base / mask, mask=True)
            rows.append(dict(subset='reference_real_good' if good else 'adapter_train', quality='good' if good else 'defect',
                file_path=image, mask_path=mask, defect_category='' if good else name, lot='lot_001' if good else '',
                source_image=source, crop_box_xywh='(0, 0, 8, 8)',
                notes='real-good crop with mild camera-like variation' if good else 'synthetic defect; pixel mask provided'))
        write_csv(root / 'fabrics' / fabric / 'manifest.csv', rows)
        for good in (True, False):
            filename = 'good.png' if good else 'defect_legacy.png'
            png(package / ('synthetic_good' if good else 'synthetic_defect') / filename, 150 + index * 10 + int(good))
            if not good:
                png(package / 'defect_masks/defect_legacy_mask.png', mask=True)
            legacy.append(dict(fabric_set=source_name, **{'class': 'good' if good else 'defect'}, filename=filename,
                source_original=source, defect_type='' if good else 'legacy_unmapped_label', notes='synthetic fixture'))
    write_csv(root / 'fabric_synthetic_testset/manifest.csv', legacy)
    png(root / 'fabric_synthetic_testset/fabric_A_good_contact.png', 220)
    (root / 'fabrics/generation_summary.json').write_text(json.dumps({'fixture': True}))
    return root

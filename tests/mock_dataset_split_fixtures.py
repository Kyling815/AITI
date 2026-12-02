"""TEMP metadata/pixel fixtures only, never trained-model evidence."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from backend.app.services.mock_dataset_audit import CLASSES, FABRICS, csv_rows
from tests.mock_dataset_audit_fixtures import make_mock, png, write_csv


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def metadata_rows(groups=5):
    rows = []
    for g in range(groups):
        for fabric, name in FABRICS.items():
            source = digest(f'source:{fabric}:{g}')
            for class_id, class_name in enumerate(CLASSES):
                good = class_id == 0
                stem = f'{fabric}_{g}_{class_id}'
                rows.append(dict(sample_id=stem, fabric_id=fabric, class_id=class_id, class_name=class_name,
                    is_good=good, mock_data=True, production_approved=False,
                    origin='derived_good' if good else 'synthetic_defect',
                    image_path=f'fabrics/{fabric}/images/{stem}.png', image_sha256=digest('image:' + stem),
                    mask_path='' if good else f'fabrics/{fabric}/masks/{stem}_mask.png',
                    mask_sha256='' if good else digest(f'mask:{g}:{class_id}'),
                    source_image_path=f'fabric_synthetic_testset/{name}/original/{g}.png',
                    source_sha256=source, source_group='source_sha256:' + source,
                    lot_group='lot_001', lot_group_verified_capture=False))
    return rows


def make_split_mock(root, groups=5):
    make_mock(root)
    for fi, (fabric, name) in enumerate(FABRICS.items()):
        base = root / 'fabrics' / fabric
        templates = csv_rows(base / 'manifest.csv')
        rows = []
        for g in range(groups):
            original = f'original_{fi}.png' if g == 0 else f'capture_{fi}_{g}.png'
            png(root / 'fabric_synthetic_testset' / name / 'original' / original, 220 + fi * 10 + g)
            for class_id, template in enumerate(templates):
                row = dict(template)
                if g:
                    image = Path(row['file_path'])
                    row['file_path'] = (image.parent / (image.stem + f'_g{g}.png')).as_posix()
                    if row['mask_path']:
                        mask = Path(row['mask_path'])
                        row['mask_path'] = (mask.parent / (image.stem + f'_g{g}_mask.png')).as_posix()
                row['source_image'] = original
                png(base / row['file_path'], 20 + fi * 80 + g * 10 + class_id)
                if row['mask_path']:
                    pixels = np.zeros((8, 8), dtype=np.uint8)
                    pixels[g % 8, g // 8] = 255
                    Image.fromarray(pixels).save(base / row['mask_path'])
                rows.append(row)
        write_csv(base / 'manifest.csv', rows)
    return root

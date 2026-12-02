"""Read-only Phase 2 data contract smoke; no model, trainer or artifacts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.ai.mock_segmentation_dataset import MockDatasetSource, NORMALIZATION, PREPROCESSING_VERSION, make_mock_dataloader
from backend.app.core.mock_segmentation_data import MockPreprocessingConfig
from backend.app.services.mock_dataset_audit import CLASSES, DISCLAIMER, LABEL


def inspect_loader(root, *, size=256, batch_size=1):
    source = MockDatasetSource(root)
    config = MockPreprocessingConfig(image_size=size)
    partitions = {}
    for partition in ('train', 'validation', 'test'):
        dataset = source.dataset(partition, config)
        counts, fabrics, labels, good, fallback, valid = Counter(), Counter(), set(), 0, 0, 0
        for batch in make_mock_dataloader(dataset, batch_size=batch_size):
            for class_id in batch['class_id'].tolist():
                counts[CLASSES[class_id]] += 1
            fabrics.update(batch['fabric_id'])
            labels.update(batch['mask'].unique().tolist())
            good += int(batch['is_good'].sum())
            fallback += int(batch['geometry_fallback'].sum())
            valid += int(batch['valid_pixels'].sum())
        partitions[partition] = {'images': len(dataset), 'good': good, 'defect': len(dataset) - good,
            'class_counts': dict(counts), 'fabrics': dict(fabrics), 'observed_mask_ids': sorted(labels),
            'geometry_fallbacks_epoch_0': fallback, 'valid_pixels_after_transform': valid,
            'augmentation_enabled': partition == 'train' and config.train_augmentation}
    return {'phase': 2, 'label': LABEL, 'disclaimer': DISCLAIMER, 'status': 'LOADER_SOFTWARE_CHECK_ONLY',
        'preprocessing_version': PREPROCESSING_VERSION, 'normalization': NORMALIZATION,
        'config': config.model_dump(mode='json'), 'split_sha256': source.split_sha256, 'partitions': partitions,
        'masks_written': False, 'training_started': False, 'production_approved': False, 'next_phase_started': False,
        'model_metrics': {'recall': None, 'precision': None, 'f1': None, 'iou': None, 'dice': None}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'Data/Mock_Data', help='Override for TEMP structural fixtures only')
    parser.add_argument('--size', type=int, choices=(256, 512), default=256)
    parser.add_argument('--batch-size', type=int, choices=(1, 2, 4), default=1)
    args = parser.parse_args()
    try:
        print(json.dumps(inspect_loader(args.root, size=args.size, batch_size=args.batch_size), indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({'phase': 2, 'label': LABEL, 'disclaimer': DISCLAIMER, 'status': 'ERROR_STOP_NO_TRAINING',
            'error_type': type(exc).__name__, 'message': str(exc), 'training_started': False}), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

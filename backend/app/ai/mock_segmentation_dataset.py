"""MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT — NOT PRODUCTION EVIDENCE.

Reads the immutable Phase 1 split, never resplits. Good masks are RAM-only.
Reuses the existing verified pair loader and paired flip/photometric transform.
No model, training, weight download, runtime wiring or registry mutation.
"""

import hashlib
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from backend.app.ai.segmentation_dataset import SegmentationPair, load_segmentation_sample, paired_segmentation_transform
from backend.app.core.mock_segmentation_data import MockPreprocessingConfig, MockSegmentationTaxonomy
from backend.app.core.segmentation_data import SegmentationAugmentationConfig, SegmentationSample
from backend.app.services.mock_dataset_audit import OUTPUT as CANONICAL, csv_rows, is_link, scoped_path, sha_file
from backend.app.services.mock_dataset_split import OUTPUT as SPLIT, PARTITIONS, json_bytes, validate_rows, verify_existing


PREPROCESSING_VERSION = 'mock_aspect_letterbox_paired_mild_v1'
NORMALIZATION = 'rgb_float_0_1_imagenet_mean_std_in_model_v1'


def _foreground(mask):
    return set(np.unique(mask)) - {0}


def letterbox_pair(pair, size):
    """One shared isotropic scale; round raster dimensions, then center-pad."""
    if type(size) is not int or size not in (256, 512):
        raise ValueError('Only 256 or 512 square inputs are supported')
    image, mask = pair.image, pair.mask
    if (image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or mask.ndim != 2
            or image.shape[:2] != mask.shape or min(mask.shape) < 1 or mask.dtype.kind not in 'iu'
            or np.any(mask < 0) or np.any(mask > 8)):
        raise ValueError('Aligned uint8 RGB image and integer 0..8 mask required')
    height, width = mask.shape
    scale = size / max(height, width)
    resized = (max(1, round(width * scale)), max(1, round(height * scale)))
    left, top = (size - resized[0]) // 2, (size - resized[1]) // 2
    canvas = Image.new('RGB', (size, size), (128, 128, 128))
    canvas.paste(Image.fromarray(image).resize(resized, Image.Resampling.BILINEAR), (left, top))
    target = np.zeros((size, size), dtype=np.int64)
    small_mask = np.asarray(Image.fromarray(mask.astype(np.uint8)).resize(resized, Image.Resampling.NEAREST))
    target[top:top + resized[1], left:left + resized[0]] = small_mask
    if _foreground(target) != _foreground(mask):
        raise ValueError('Letterbox erased a defect class; review resolution/preprocessing, never invent foreground')
    valid = np.zeros_like(target, dtype=bool)
    valid[top:top + resized[1], left:left + resized[0]] = True
    geometry = {'original_hw': (height, width), 'resized_hw': (resized[1], resized[0]),
                'padding_ltrb': (left, top, size - resized[0] - left, size - resized[1] - top), 'scale': scale}
    return SegmentationPair(np.asarray(canvas).copy(), target, pair.sample_id), valid, geometry


def preprocess_mock_pair(pair, config, *, partition, epoch=0):
    if not isinstance(config, MockPreprocessingConfig) or partition not in PARTITIONS or type(epoch) is not int or epoch < 0:
        raise ValueError('Valid development partition and nonnegative integer epoch required')
    base, valid, geometry = letterbox_pair(pair, config.image_size)
    transformed, fallback = base, False
    augmented = partition == 'train' and config.train_augmentation
    if augmented:
        seed = hashlib.sha256(f'{config.seed}|{epoch}|{partition}|{pair.sample_id}'.encode()).digest()
        rng = np.random.default_rng(int.from_bytes(seed[:8], 'big'))
        scale, angle = rng.uniform(1, config.max_scale), math.radians(rng.uniform(-config.rotation_degrees, config.rotation_degrees))
        a, b = math.cos(angle) / scale, math.sin(angle) / scale
        d, e = -b, a
        center = config.image_size / 2
        matrix = (a, b, center - (a + b) * center, d, e, center - (d + e) * center)
        def affine(array, interpolation, fill):
            return np.asarray(Image.fromarray(array).transform((config.image_size,) * 2, Image.Transform.AFFINE,
                matrix, resample=interpolation, fillcolor=fill)).copy()
        image = affine(base.image, Image.Resampling.BILINEAR, (128, 128, 128))
        mask = affine(base.mask.astype(np.uint8), Image.Resampling.NEAREST, 0).astype(np.int64)
        candidate_valid = affine(valid.astype(np.uint8), Image.Resampling.NEAREST, 0).astype(bool)
        # Conservative data-transform guard, NOT a model acceptance threshold.
        retained = all(np.count_nonzero(mask == c) >= config.min_foreground_retention * np.count_nonzero(base.mask == c)
                       for c in _foreground(base.mask))
        fallback = _foreground(mask) != _foreground(base.mask) or not retained
        if not fallback:
            transformed, valid = SegmentationPair(image, mask, pair.sample_id), candidate_valid
        flip = rng.random() < config.horizontal_flip_probability
        transform_config = SegmentationAugmentationConfig(enabled=True, horizontal_flip_probability=float(flip),
            vertical_flip_probability=0, rotate_quarter_turns=False, brightness_delta=config.brightness_delta,
            contrast_range=(1 - config.contrast_delta, 1 + config.contrast_delta))
        transformed = paired_segmentation_transform(transformed, transform_config, seed=int.from_bytes(seed[8:16], 'big'))
        if flip:
            valid = valid[:, ::-1]
        noisy = transformed.image.astype(np.float32)
        if config.noise_std:
            noisy += rng.normal(0, config.noise_std * 255, noisy.shape)
        image = np.clip(np.round(noisy), 0, 255).astype(np.uint8)
        transformed = SegmentationPair(image, transformed.mask, pair.sample_id)
    image = torch.from_numpy(transformed.image.transpose(2, 0, 1).copy()).float().div_(255)
    mask = torch.from_numpy(transformed.mask.copy()).long()
    valid_tensor = torch.from_numpy(valid.copy()).bool()
    if (not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1 or mask.min() < 0 or mask.max() > 8
            or torch.any(mask[~valid_tensor] != 0) or _foreground(transformed.mask) != _foreground(pair.mask)):
        raise ValueError('Invalid transformed image/mask/valid-region contract')
    return {'image': image, 'mask': mask, 'valid_pixels': valid_tensor, 'sample_id': pair.sample_id,
            'geometry': geometry, 'augmentation_applied': augmented, 'geometry_fallback': fallback}


class MockDatasetSource:
    """Verified snapshot, shared by three datasets to avoid three full re-audits.

    Per-item image/mask and original-source hashes are still checked on access.
    Only immutable typed sample records are exposed, never regenerated splits.
    """
    def __init__(self, mock_root):
        supplied = Path(mock_root).absolute()
        if not supplied.is_dir() or is_link(supplied):
            raise ValueError('Physical Mock_Data root required')
        self.root = supplied.resolve()
        self.split = verify_existing(self.root)
        split_path = scoped_path(self.root, self.root, SPLIT)
        split_bytes = split_path.read_bytes()
        if split_bytes != json_bytes(self.split):
            raise ValueError('Split changed after verification; refuse mismatched provenance')
        self.split_sha256 = hashlib.sha256(split_bytes).hexdigest()
        path = scoped_path(self.root, self.root, CANONICAL)
        if sha_file(path) != self.split['manifest']['sha256']:
            raise ValueError('Canonical manifest changed after split verification')
        rows = csv_rows(path)
        for row in rows:
            row['class_id'] = int(row['class_id'])
            for field in ('is_good', 'mock_data', 'production_approved'):
                if row[field] not in ('true', 'false'):
                    raise ValueError('Explicit canonical booleans required')
                row[field] = row[field] == 'true'
        validate_rows(rows)
        if set(self.split['assignments']) != {r['sample_id'] for r in rows}:
            raise ValueError('Canonical sample membership changed')
        self.taxonomy = MockSegmentationTaxonomy()
        self.records = tuple((SegmentationSample(sample_id=r['sample_id'], fabric_id=r['fabric_id'],
            image_path=r['image_path'], image_sha256=r['image_sha256'], mask_path=r['mask_path'] or None,
            mask_sha256=r['mask_sha256'] or None, label='normal' if r['is_good'] else 'defect',
            defect_classes=() if r['is_good'] else (r['class_name'],),
            mask_encoding='class_ids' if r['is_good'] else 'binary_255',
            binary_class_name=None if r['is_good'] else r['class_name'], mask_coordinates='raw_image',
            origin='synthetic', annotation_source='synthetic_fixture', source_id=r['source_group'],
            source_sha256=r['source_sha256'], split=self.split['assignments'][r['sample_id']]),
            r['source_image_path']) for r in sorted(rows, key=lambda row: row['sample_id']))

    def dataset(self, partition, config=None):
        return MockSegmentationDataset(self, partition=partition, config=config)


class MockSegmentationDataset(Dataset):
    def __init__(self, source, *, partition, config=None):
        if not isinstance(source, MockDatasetSource) or partition not in PARTITIONS:
            raise ValueError('Verified mock source and train/validation/test required')
        if config is not None and not isinstance(config, MockPreprocessingConfig):
            raise ValueError('MockPreprocessingConfig required')
        self.source, self.partition = source, partition
        self.config, self.epoch = config or MockPreprocessingConfig(), 0
        self.records = tuple(r for r in source.records if r[0].split == partition)
        if not self.records:
            raise ValueError('Empty mock partition')

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        if type(epoch) is not int or epoch < 0:
            raise ValueError('Epoch must be a nonnegative integer')
        self.epoch = epoch

    def __getitem__(self, index):
        sample, source_image = self.records[index]
        # Recheck containment/links each access; existing generic pair loader is unscoped.
        for value in (sample.image_path, sample.mask_path, source_image):
            if value:
                scoped_path(self.source.root, self.source.root, value)
        if sha_file(scoped_path(self.source.root, self.source.root, source_image)) != sample.source_sha256:
            raise ValueError('Original source checksum changed')
        pair = load_segmentation_sample(sample, self.source.taxonomy, base_dir=self.source.root, allow_synthetic=True)
        result = preprocess_mock_pair(pair, self.config, partition=self.partition, epoch=self.epoch)
        result.update(fabric_id=sample.fabric_id, class_id=0 if sample.label == 'normal' else self.source.taxonomy.classes.index(sample.binary_class_name),
                      is_good=sample.label == 'normal', mock_data=True, production_approved=False)
        return result


def make_mock_dataloader(dataset, *, batch_size=1, num_workers=0):
    if not isinstance(dataset, MockSegmentationDataset):
        raise ValueError('Verified mock dataset required')
    if type(batch_size) is not int or not 1 <= batch_size <= 4 or type(num_workers) is not int or not 0 <= num_workers <= 2:
        raise ValueError('Batch size 1..4 and workers 0..2 only; start with batch=1/workers=0')
    generator = torch.Generator().manual_seed(dataset.config.seed + dataset.epoch)
    # Workers respawn per iterator, receiving the latest set_epoch state.
    return DataLoader(dataset, batch_size=batch_size, shuffle=dataset.partition == 'train', num_workers=num_workers,
                      generator=generator, persistent_workers=False, drop_last=False)

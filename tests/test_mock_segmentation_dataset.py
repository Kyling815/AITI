"""Analytical RAM/TEMP software checks, not defect model evaluation."""

from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError
import torch

from backend.app.ai.segmentation_dataset import SegmentationPair
from backend.app.ai.mock_segmentation_dataset import letterbox_pair, preprocess_mock_pair
from backend.app.core.mock_segmentation_data import MockPreprocessingConfig, MockSegmentationTaxonomy
from backend.app.core.segmentation_data import SegmentationTaxonomy
from backend.app.services.mock_dataset_audit import CLASSES


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def pair(class_id=5, *, height=48, width=96):
    mask = np.zeros((height, width), dtype=np.int64)
    mask[height // 4:height * 3 // 4, width // 4:width * 3 // 4] = class_id
    image = np.repeat(((mask > 0) * 255).astype(np.uint8)[..., None], 3, axis=2)
    return SegmentationPair(image, mask, 'analytical_pair')


def test_mock_taxonomy_is_exact_and_does_not_widen_legacy_contract():
    assert MockSegmentationTaxonomy().classes == CLASSES
    assert MockSegmentationTaxonomy().ignore_index is None
    with pytest.raises(ValidationError):
        SegmentationTaxonomy(classes=CLASSES)
    for values in ({'classes': ('background', 'defect')}, {'ignore_index': 255}, {'classes': tuple(reversed(CLASSES))}):
        with pytest.raises(ValidationError):
            MockSegmentationTaxonomy(**values)


@pytest.mark.parametrize('values', [{'image_size': 128}, {'image_size': True}, {'image_size': '256'}, {'seed': -1},
    {'seed': True}, {'rotation_degrees': 90}, {'max_scale': 2}, {'noise_std': float('nan')},
    {'noise_std': float('inf')}, {'train_augmentation': 1}, {'unknown': 0}, {'min_foreground_retention': 0}])
def test_invalid_or_strong_preprocessing_config_is_rejected(values):
    with pytest.raises(ValidationError):
        MockPreprocessingConfig(**values)


@pytest.mark.parametrize('size', [256, 512])
@pytest.mark.parametrize('hw', [(48, 96), (96, 48), (41, 73)])
def test_letterbox_aspect_ratio_center_padding_and_nearest_ids(size, hw):
    source = pair(height=hw[0], width=hw[1])
    output, valid, geometry = letterbox_pair(source, size)
    h, w = geometry['resized_hw']
    scale = size / max(hw)
    assert abs(h - hw[0] * scale) <= 0.5 and abs(w - hw[1] * scale) <= 0.5
    assert output.image.shape == (size, size, 3) and output.mask.shape == (size, size)
    assert valid.sum() == h * w and not output.mask[~valid].any()
    assert set(np.unique(output.mask)) == {0, 5}
    assert geometry['original_hw'] == hw
    assert output.mask.dtype == np.int64
    assert abs(geometry['padding_ltrb'][0] - geometry['padding_ltrb'][2]) <= 1
    assert abs(geometry['padding_ltrb'][1] - geometry['padding_ltrb'][3]) <= 1


@pytest.mark.parametrize('class_id', range(9))
def test_binary_semantic_ids_good_background_and_rgb_normalization(class_id):
    output = preprocess_mock_pair(pair(class_id), MockPreprocessingConfig(), partition='validation')
    assert output['image'].shape == (3, 256, 256) and output['image'].dtype == torch.float32
    assert output['mask'].dtype == torch.int64 and output['valid_pixels'].dtype == torch.bool
    assert set(output['mask'].unique().tolist()) == ({0} if class_id == 0 else {0, class_id})
    assert torch.isfinite(output['image']).all() and 0 <= output['image'].min() <= output['image'].max() <= 1
    assert output['image'][0].equal(output['image'][1]) and output['image'][1].equal(output['image'][2])
    assert output['image'][:, output['valid_pixels']].max() == (0 if class_id == 0 else 1)
    if class_id == 0:
        assert not output['image'][:, output['valid_pixels']].any()
        assert not output['mask'].any()


@pytest.mark.parametrize('partition', ['validation', 'test'])
def test_evaluation_is_deterministic_despite_epoch_seed_and_augmentation_settings(partition):
    first = preprocess_mock_pair(pair(), MockPreprocessingConfig(), partition=partition, epoch=0)
    second = preprocess_mock_pair(pair(), MockPreprocessingConfig(seed=99, rotation_degrees=5), partition=partition, epoch=77)
    for key in ('image', 'mask', 'valid_pixels'):
        assert first[key].equal(second[key])
    assert not first['augmentation_applied'] and not second['augmentation_applied']


def test_train_seed_epoch_reproducibility_and_input_not_mutated():
    source = pair()
    saved_image, saved_mask = source.image.copy(), source.mask.copy()
    config = MockPreprocessingConfig()
    a = preprocess_mock_pair(source, config, partition='train', epoch=0)
    b = preprocess_mock_pair(source, config, partition='train', epoch=0)
    c = preprocess_mock_pair(source, config, partition='train', epoch=1)
    assert a['image'].equal(b['image']) and a['mask'].equal(b['mask'])
    assert not a['image'].equal(c['image'])
    np.testing.assert_array_equal(source.image, saved_image)
    np.testing.assert_array_equal(source.mask, saved_mask)


@pytest.mark.parametrize('seed', range(8))
def test_paired_small_affine_flip_alignment_valid_region_and_no_new_classes(seed):
    config = MockPreprocessingConfig(seed=seed, brightness_delta=0, contrast_delta=0, noise_std=0)
    out = preprocess_mock_pair(pair(), config, partition='train')
    foreground = (out['image'][0] > 0.5) & out['valid_pixels']
    target = out['mask'] > 0
    intersection = int((foreground & target).sum())
    union = int((foreground | target).sum())
    assert intersection / union > 0.96  # Analytical interpolation check, not model IoU.
    assert set(out['mask'].unique().tolist()) == {0, 5}
    assert not out['mask'][~out['valid_pixels']].any()


def test_train_disabled_is_identical_to_evaluation_and_does_not_touch_global_rng():
    state = np.random.get_state()
    torch_state = torch.random.get_rng_state().clone()
    train = preprocess_mock_pair(pair(), MockPreprocessingConfig(train_augmentation=False), partition='train')
    evaluate = preprocess_mock_pair(pair(), MockPreprocessingConfig(), partition='validation')
    assert train['image'].equal(evaluate['image']) and train['mask'].equal(evaluate['mask'])
    np.testing.assert_array_equal(state[1], np.random.get_state()[1])
    assert torch_state.equal(torch.random.get_rng_state())


def test_real_1280_960_geometry_is_256_192_with_32_pixel_top_bottom_padding():
    _, valid, geometry = letterbox_pair(pair(height=960, width=1280), 256)
    assert geometry['resized_hw'] == (192, 256) and geometry['padding_ltrb'] == (0, 32, 0, 32)
    assert valid.sum() == 49152


def test_foreground_erased_by_resolution_is_rejected_not_invented():
    mask = np.zeros((64, 1024), dtype=np.int64)
    mask[0, 0] = 1
    with pytest.raises(ValueError, match='erased'):
        letterbox_pair(SegmentationPair(np.zeros((64, 1024, 3), dtype=np.uint8), mask, 'tiny'), 256)


def test_edge_defect_loss_rejects_geometry_but_keeps_other_train_augmentation():
    mask = np.zeros((256, 256), dtype=np.int64)
    mask[:3, :3] = 7
    source = SegmentationPair(np.repeat((mask > 0).astype(np.uint8)[..., None] * 255, 3, axis=2), mask, 'edge')
    outputs = [preprocess_mock_pair(source, MockPreprocessingConfig(seed=i, max_scale=1.1, rotation_degrees=5), partition='train') for i in range(10)]
    assert any(out['geometry_fallback'] for out in outputs)
    assert all(7 in out['mask'].unique() and out['augmentation_applied'] for out in outputs)


@pytest.mark.parametrize('failure', ['geometry', 'fractional', 'unknown_class', 'size', 'partition', 'epoch'])
def test_invalid_pair_or_preprocessing_request_fails(failure):
    source = pair()
    if failure == 'geometry':
        source = replace(source, mask=source.mask[:-1])
    elif failure == 'fractional':
        source = replace(source, mask=source.mask.astype(np.float32))
    elif failure == 'unknown_class':
        source = replace(source, mask=np.full_like(source.mask, 255))
    if failure == 'size':
        with pytest.raises(ValueError):
            letterbox_pair(source, 128)
    else:
        with pytest.raises(ValueError):
            preprocess_mock_pair(source, MockPreprocessingConfig(), partition='historical_locked' if failure == 'partition' else 'train', epoch=-1 if failure == 'epoch' else 0)

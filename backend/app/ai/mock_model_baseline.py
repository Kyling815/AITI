"""Phase 3 only: independent pretrained encoder + RANDOM nine-class decoder.

MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT — NOT PRODUCTION EVIDENCE.
No loss, optimizer, backward, candidate registration or persistent checkpoint.
The checked loader handoff seals raw pixels AND valid-region supervision.
Tensor values alone cannot identify normalization history if still in [0,1].
"""

from dataclasses import dataclass
import hashlib

import torch

from backend.app.ai.mock_segmentation_dataset import NORMALIZATION, PREPROCESSING_VERSION, MockSegmentationDataset, make_mock_dataloader
from backend.app.ai.segmentation_model import PREPROCESSING, ResNet18UNet
from backend.app.core.mock_segmentation_data import MockSegmentationTaxonomy
from backend.app.services.mock_dataset_audit import CLASSES


RAW_RGB = 'rgb_float32_0_1_imagenet_normalizations_0'


def tensor_sha256(value):
    if not isinstance(value, torch.Tensor):
        raise ValueError('Tensor required')
    header = f'{value.dtype}|{tuple(value.shape)}|'.encode()
    return hashlib.sha256(header + value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@dataclass(frozen=True)
class MockBaselineBatch:
    image: torch.Tensor
    mask: torch.Tensor
    valid_pixels: torch.Tensor
    sample_ids: tuple[str, ...]
    image_sha256: str
    mask_sha256: str
    valid_sha256: str
    split_sha256: str
    preprocessing_version: str = PREPROCESSING_VERSION
    normalization: str = RAW_RGB


@dataclass(frozen=True)
class MockBaselineOutput:
    logits: torch.Tensor  # Raw float32 [B,9,256,256], no softmax/argmax.
    mask: torch.Tensor
    valid_pixels: torch.Tensor
    sample_ids: tuple[str, ...]


def _seal_loader_batch(batch, split_sha256):
    """Trusted loader boundary only, NOT a detector of arbitrary tensor history."""
    image, mask, valid = (batch[k].clone() for k in ('image', 'mask', 'valid_pixels'))
    result = MockBaselineBatch(image, mask, valid, tuple(batch['sample_id']), tensor_sha256(image),
        tensor_sha256(mask), tensor_sha256(valid), split_sha256)
    validate_baseline_batch(result)
    return result


def capture_baseline_batch(dataset):
    if not isinstance(dataset, MockSegmentationDataset) or dataset.config.image_size != 256:
        raise ValueError('Actual mock loader with input size 256 required')
    # Always batch=1 first. No batch=2/4 GPU capacity assumption.
    return _seal_loader_batch(next(iter(make_mock_dataloader(dataset, batch_size=1, num_workers=0))), dataset.source.split_sha256)


def validate_baseline_batch(batch):
    if not isinstance(batch, MockBaselineBatch) or batch.normalization != RAW_RGB or batch.preprocessing_version != PREPROCESSING_VERSION:
        raise ValueError('Raw loader handoff required: reject external/double ImageNet normalization')
    images, mask, valid = batch.image, batch.mask, batch.valid_pixels
    if (images.shape != (1, 3, 256, 256) or images.dtype != torch.float32 or not torch.isfinite(images).all()
            or images.min() < 0 or images.max() > 1):
        raise ValueError('Phase 3 batch=1 float32 RGB [0,1] input required; reject double normalization')
    if (mask.shape != (1, 256, 256) or mask.dtype != torch.int64 or mask.min() < 0 or mask.max() > 8
            or valid.shape != mask.shape or valid.dtype != torch.bool or not valid.any()
            or valid.device != mask.device or images.device != mask.device or torch.any(mask[~valid] != 0)
            or len(batch.sample_ids) != 1):
        raise ValueError('Int64 0..8 targets and preserved boolean valid_pixels required')
    checks = ((images, batch.image_sha256), (mask, batch.mask_sha256), (valid, batch.valid_sha256))
    if any(tensor_sha256(tensor) != digest for tensor, digest in checks):
        raise ValueError('Loader tensor changed after handoff: reject double normalization or supervision mutation')
    return batch


def build_mock_baseline(*, seed=42):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Bounded integer seed required')
    if NORMALIZATION != PREPROCESSING:
        raise ValueError('Loader/model normalization declarations disagree')
    # Preserve the caller CPU RNG; no anomaly cache/factory is accessed.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = ResNet18UNet(MockSegmentationTaxonomy(), pretrained=True)
    return model.eval()


def parameter_summary(model):
    def count(module):
        return sum(p.numel() for p in module.parameters())
    return {'total': count(model), 'encoder': count(model.encoder), 'decoder': count(model.decoder),
        'head': count(model.head), 'requires_grad': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'parameter_bytes': sum(p.numel() * p.element_size() for p in model.parameters()),
        'buffer_bytes': sum(b.numel() * b.element_size() for b in model.buffers())}


def forward_mock_baseline(model, batch):
    validate_baseline_batch(batch)
    if (not isinstance(model, ResNet18UNet) or model.taxonomy.classes != CLASSES or model.head.out_channels != 9
            or model.training or any(layer.training for layer in model.modules())):
        raise ValueError('Independent nine-class baseline must be in eval mode; Phase 3 never trains')
    if next(model.parameters()).device != batch.image.device or next(model.parameters()).dtype != torch.float32:
        raise ValueError('Batch/model device and float32 dtype must agree')
    mean = torch.tensor((0.485, 0.456, 0.406), device=batch.image.device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=batch.image.device).view(1, 3, 1, 1)
    if not torch.equal(model.rgb_mean, mean) or not torch.equal(model.rgb_std, std):
        raise ValueError('Unexpected ImageNet normalization buffers')
    expected = (batch.image - mean) / std
    calls = []
    def check_conv_input(module, args):
        calls.append(True)
        if not torch.equal(args[0], expected):
            raise ValueError('Encoder must receive exactly one ImageNet normalization')
    hook = model.encoder.conv1.register_forward_pre_hook(check_conv_input)
    try:
        with torch.inference_mode():
            logits = model(batch.image)
        if (len(calls) != 1 or logits.shape != (1, 9, 256, 256) or logits.dtype != torch.float32
                or not torch.isfinite(logits).all()):
            raise ValueError('Invalid raw logits or normalization call count')
    finally:
        hook.remove()
    # Preserve targets/valid pixels explicitly for the later loss/metric phase.
    return MockBaselineOutput(logits, batch.mask, batch.valid_pixels, batch.sample_ids)

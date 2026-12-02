"""Dedicated Phase 3 unit suite: NO loss, optimizer, backward or training."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from backend.app.ai import mock_model_baseline as baseline
from backend.app.ai.dense_feature_extractor import SharedDenseResNet18
from backend.app.ai.segmentation_model import ResNet18UNet, cached_resnet18_weights
from backend.app.services.mock_dataset_audit import CLASSES
from tests.mock_model_baseline_fixtures import analytical_batch, baseline_model, inference_only_cpu, state_hashes


def test_existing_architecture_pretrained_nine_class_random_decoder_and_parameter_count(baseline_model):
    model = baseline_model
    assert type(model) is ResNet18UNet and model.taxonomy.classes == CLASSES
    assert model.head.out_channels == 9 and not any(m.training for m in model.modules())
    official, digest = cached_resnet18_weights()
    assert model.encoder_weights_sha256 == digest
    for name, value in model.encoder.state_dict().items():
        if name.endswith('.num_batches_tracked') and name not in official:
            # Original official V1 cache predates this BN bookkeeping buffer;
            # PyTorch's strict loader supplies zero, not learned fabric weights.
            assert int(value) == 0
        else:
            assert torch.equal(value, official[name])
    assert not any(isinstance(m, (nn.Softmax, nn.LogSoftmax)) for m in model.modules())
    counts = baseline.parameter_summary(model)
    assert counts == {'total': 12461017, 'encoder': 11176512, 'decoder': 1284352, 'head': 153,
        'requires_grad': 12461017, 'parameter_bytes': 49844068, 'buffer_bytes': 38584}


def test_factory_seed_reproducible_independent_and_does_not_mutate_caller_rng(baseline_model):
    rng = torch.random.get_rng_state().clone()
    other = baseline.build_mock_baseline()
    assert rng.equal(torch.random.get_rng_state())
    assert state_hashes(other) == state_hashes(baseline_model)
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(other.parameters(), baseline_model.parameters()))
    changed = baseline.build_mock_baseline(seed=43)
    assert torch.equal(changed.encoder.conv1.weight, other.encoder.conv1.weight)
    assert not torch.equal(changed.head.weight, other.head.weight)


@pytest.mark.parametrize('seed', [True, -1, 2**32, 1.5])
def test_bad_seed_rejected(seed):
    with pytest.raises(ValueError, match='seed'):
        baseline.build_mock_baseline(seed=seed)


def test_loader_model_declaration_mismatch_fails_before_instantiation(monkeypatch):
    monkeypatch.setattr(baseline, 'NORMALIZATION', 'already_imagenet_normalized')
    with pytest.raises(ValueError, match='declarations'):
        baseline.build_mock_baseline()


def test_missing_pretrained_cache_never_downloads_or_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.hub, 'get_dir', lambda: str(tmp_path))
    with patch('torch.hub.download_url_to_file', side_effect=AssertionError('no weight download')):
        with pytest.raises(FileNotFoundError, match='not cached'):
            baseline.build_mock_baseline()


def test_raw_logits_exact_head_output_single_normalization_and_no_updates(baseline_model, analytical_batch, monkeypatch):
    model, batch = baseline_model, analytical_batch
    before, raw = state_hashes(model), batch.image.clone()
    observed, head = [], []
    conv_hook = model.encoder.conv1.register_forward_pre_hook(lambda module, args: observed.append(args[0].detach().clone()))
    head_hook = model.head.register_forward_hook(lambda module, args, output: head.append(output))
    monkeypatch.setattr(model, 'predict', lambda *a, **kw: (_ for _ in ()).throw(AssertionError('No predict/softmax path')))
    try:
        first = baseline.forward_mock_baseline(model, batch)
        second = baseline.forward_mock_baseline(model, batch)
    finally:
        conv_hook.remove()
        head_hook.remove()
    assert first.logits.shape == (1, 9, 256, 256) and first.logits.dtype == torch.float32
    assert first.logits is head[0] and second.logits is head[1]
    assert torch.isfinite(first.logits).all() and first.logits.equal(second.logits)
    expected = (raw - model.rgb_mean) / model.rgb_std
    assert len(observed) == 2 and all(value.equal(expected) for value in observed)
    assert batch.image.equal(raw) and first.valid_pixels is batch.valid_pixels and first.mask is batch.mask
    assert first.sample_ids == batch.sample_ids and before == state_hashes(model)
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize('failure', ['nan', 'inf', 'negative', 'over_one', 'float64', 'fp16', 'integer', 'wrong_channels', 'wrong_size', 'empty_batch'])
def test_bad_input_shape_dtype_range_or_capacity_contract_rejected(analytical_batch, failure):
    image = analytical_batch.image.clone()
    if failure == 'nan': image[0, 0, 0, 0] = float('nan')
    elif failure == 'inf': image[0, 0, 0, 0] = float('inf')
    elif failure == 'negative': image[0, 0, 0, 0] = -0.1
    elif failure == 'over_one': image[0, 0, 0, 0] = 1.1
    elif failure == 'float64': image = image.double()
    elif failure == 'fp16': image = image.half()
    elif failure == 'integer': image = image.long()
    elif failure == 'wrong_channels': image = image[:, :1]
    elif failure == 'wrong_size': image = image[:, :, :128]
    else: image = image[:0]
    with pytest.raises(ValueError, match='batch=1'):
        baseline.validate_baseline_batch(replace(analytical_batch, image=image))


@pytest.mark.parametrize('failure', ['mask_float', 'class_9', 'class_negative', 'mask_shape', 'valid_float', 'valid_shape', 'valid_empty', 'padding_foreground', 'sample_count'])
def test_invalid_supervision_valid_region_or_identity_shape_rejected(analytical_batch, failure):
    mask, valid = analytical_batch.mask.clone(), analytical_batch.valid_pixels.clone()
    if failure == 'mask_float': mask = mask.float()
    elif failure == 'class_9': mask[:, 80, 90] = 9
    elif failure == 'class_negative': mask[:, 80, 90] = -1
    elif failure == 'mask_shape': mask = mask[:, :128]
    elif failure == 'valid_float': valid = valid.float()
    elif failure == 'valid_shape': valid = valid[:, :128]
    elif failure == 'valid_empty': valid[:] = False
    elif failure == 'padding_foreground': mask[:, 0, 0] = 1
    altered = replace(analytical_batch, mask=mask, valid_pixels=valid,
        sample_ids=() if failure == 'sample_count' else analytical_batch.sample_ids)
    with pytest.raises(ValueError, match='valid_pixels'):
        baseline.validate_baseline_batch(altered)


@pytest.mark.parametrize('field', ['image', 'mask', 'valid_pixels'])
def test_in_range_post_handoff_mutation_rejected_by_checksum(analytical_batch, field):
    tensor = getattr(analytical_batch, field).clone()
    if field == 'image': tensor[:, :, 80, 90] = 0.75
    elif field == 'mask': tensor[:, 80, 90] = 6
    else: tensor[:, 32, 0] = False
    with pytest.raises(ValueError, match='changed after handoff'):
        baseline.validate_baseline_batch(replace(analytical_batch, **{field: tensor}))


def test_double_normalization_within_unit_interval_still_rejected(analytical_batch):
    mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    raw = (mean + std * 0.5).expand(1, 3, 256, 256).clone()
    sealed = baseline._seal_loader_batch({'image': raw, 'mask': analytical_batch.mask,
        'valid_pixels': analytical_batch.valid_pixels, 'sample_id': analytical_batch.sample_ids}, '1' * 64)
    normalized = (raw - mean) / std
    assert 0 <= normalized.min() <= normalized.max() <= 1
    with pytest.raises(ValueError, match='changed after handoff'):
        baseline.validate_baseline_batch(replace(sealed, image=normalized))


@pytest.mark.parametrize('values', [{'normalization': 'imagenet_once'}, {'preprocessing_version': 'unknown'}])
def test_unknown_or_already_normalized_handoff_rejected(analytical_batch, values):
    with pytest.raises(ValueError, match='double'):
        baseline.validate_baseline_batch(replace(analytical_batch, **values))


def test_encoder_hook_detects_additional_normalization_and_removes_own_hook(baseline_model, analytical_batch):
    model = baseline_model
    def double_normalize(module, args):
        return ((args[0] - model.rgb_mean) / model.rgb_std,)
    with model.encoder.conv1.register_forward_pre_hook(double_normalize):
        count = len(model.encoder.conv1._forward_pre_hooks)
        with pytest.raises(ValueError, match='exactly one'):
            baseline.forward_mock_baseline(model, analytical_batch)
        assert len(model.encoder.conv1._forward_pre_hooks) == count


@pytest.mark.parametrize('failure', ['training', 'head', 'mean', 'std', 'dtype', 'no_encoder_call', 'bad_logits'])
def test_wrong_model_mode_buffers_or_forward_path_fail_closed(baseline_model, analytical_batch, failure, monkeypatch):
    model = baseline_model
    if failure == 'training': monkeypatch.setattr(model, 'training', True)
    elif failure == 'head': monkeypatch.setattr(model.head, 'out_channels', 2)
    elif failure in ('mean', 'std'): monkeypatch.setattr(model, 'rgb_' + failure, torch.zeros((1, 3, 1, 1)))
    elif failure == 'dtype':
        # A separate model avoids converting the module-scoped fixture in place.
        model = baseline.build_mock_baseline().double()
    elif failure == 'no_encoder_call': monkeypatch.setattr(model, 'forward', lambda images: torch.zeros((1, 9, 256, 256)))
    else:
        monkeypatch.setattr(model.head, 'forward', lambda features: torch.full((1, 9, 256, 256), float('nan')))
    count = len(model.encoder.conv1._forward_pre_hooks)
    with pytest.raises(ValueError):
        baseline.forward_mock_baseline(model, analytical_batch)
    assert len(model.encoder.conv1._forward_pre_hooks) == count


def test_strict_state_dict_roundtrip_and_bad_state_rejected_in_temp(baseline_model, analytical_batch, tmp_path):
    before = baseline.forward_mock_baseline(baseline_model, analytical_batch).logits
    path = tmp_path / 'untrained_software_state.pt'
    torch.save(baseline_model.state_dict(), path)
    restored = baseline.build_mock_baseline(seed=43)
    values = torch.load(path, map_location='cpu', weights_only=True)
    restored.load_state_dict(values, strict=True)
    assert baseline.forward_mock_baseline(restored, analytical_batch).logits.equal(before)
    assert state_hashes(restored) == state_hashes(baseline_model)
    values.pop('head.weight')
    with pytest.raises(RuntimeError):
        restored.load_state_dict(values, strict=True)


def test_all_anomaly_and_supervised_storages_independent_no_mutation(baseline_model, analytical_batch):
    anomaly = SharedDenseResNet18(device='cpu', use_pretrained_weights=True)
    before = state_hashes(anomaly.model)
    addresses = {value.untyped_storage().data_ptr() for value in anomaly.model.state_dict().values()}
    assert all(v.untyped_storage().data_ptr() not in addresses for v in baseline_model.state_dict().values())
    baseline.forward_mock_baseline(baseline_model, analytical_batch)
    assert before == state_hashes(anomaly.model)


def test_tensor_hash_binds_dtype_shape_not_strides_and_requires_tensor():
    assert baseline.tensor_sha256(torch.zeros(2, dtype=torch.float32)) != baseline.tensor_sha256(torch.zeros(1, dtype=torch.float64))
    x = torch.arange(12).view(3, 4).T
    assert baseline.tensor_sha256(x) == baseline.tensor_sha256(x.contiguous())
    with pytest.raises(ValueError):
        baseline.tensor_sha256('not_a_tensor')

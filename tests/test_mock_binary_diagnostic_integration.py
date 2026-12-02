"""Actual four TRAIN images, binary model, CPU/eager CUDA; no held-out scoring."""

from io import BytesIO
import json
import os
from pathlib import Path
import subprocess

import pytest
import torch

from backend.app.ai.mock_binary_diagnostic import (
    TINY_IDS, BinaryMaskedLoss, build_binary_baseline, build_binary_optimizer,
    assert_binary_dataset, forward_binary, train_binary_epoch, evaluate_binary_tiny,
)
from backend.app.ai.mock_model_baseline import build_mock_baseline, tensor_sha256
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from backend.app.ai.mock_training_loop import build_mock_optimizer
from scripts.run_mock_tiny_diagnostics import ORIGINAL, verify_reference

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def dataset():
    return verify_reference(json.loads(ORIGINAL.read_text(encoding='utf-8')), MockDatasetSource(ROOT / 'Data/Mock_Data'))


@pytest.fixture(autouse=True)
def limited_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_actual_model_only_head_changes_same_seed_independent_storage():
    rng = torch.random.get_rng_state().clone()
    binary, nine = build_binary_baseline(), build_mock_baseline(seed=42)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert binary.head.out_channels == 2 and nine.head.out_channels == 9
    assert not ({p.data_ptr() for p in binary.parameters()} & {p.data_ptr() for p in nine.parameters()})
    original = nine.state_dict()
    assert all(torch.equal(v, original[k]) for k, v in binary.state_dict().items() if not k.startswith('head.'))
    assert sum(p.numel() for p in binary.parameters()) == 12460898
    with pytest.raises(ValueError, match='nine-class'): build_mock_optimizer(binary)
    with pytest.raises(ValueError, match='seed'): build_binary_baseline(seed=43)


def test_actual_loader_unchanged_ram_remap_normalization_and_raw_logits(dataset):
    assert dataset.sample_ids == TINY_IDS
    assert_binary_dataset(dataset)
    model = build_binary_baseline()
    from torch.utils.data import DataLoader
    raw_items = list(DataLoader(dataset, batch_size=1, shuffle=False))
    counts = []
    with torch.no_grad():
        for raw in raw_items:
            original = {k: raw[k].clone() for k in ('image', 'mask', 'valid_pixels')}
            logits, batch, target = forward_binary(model, raw, dataset.source.split_sha256, 'cpu')
            assert logits.shape == (1, 2, 256, 256) and torch.isfinite(logits).all()
            assert torch.equal(target, (original['mask'] > 0).long())
            assert target.data_ptr() != batch.mask.data_ptr()
            assert all(torch.equal(raw[k], original[k]) for k in original)
            assert batch.valid_pixels.sum() == 49152 and not target[~batch.valid_pixels].any()
            counts.append(int(target[batch.valid_pixels].sum()))
    assert counts == [0, 85, 1024, 53]
    model.rgb_mean.zero_()
    with pytest.raises(ValueError, match='normalization'):
        forward_binary(model, raw_items[0], dataset.source.split_sha256, 'cpu')


def test_cpu_training_step_finite_frozen_bn_deterministic_and_state_roundtrip(dataset):
    model = build_binary_baseline()
    before = {k: tensor_sha256(v) for k, v in model.state_dict().items()}
    optimizer = build_binary_optimizer(model)
    train = train_binary_epoch(model, dataset, BinaryMaskedLoss(), optimizer, device='cpu', epoch=1)
    assert train['optimizer_steps'] == 4 and train['finite_gradient_parameter_tensors'] == 92
    assert tensor_sha256(model.encoder.conv1.weight) != before['encoder.conv1.weight']
    assert tensor_sha256(model.head.weight) != before['head.weight']
    assert all(tensor_sha256(v) == before[k] for k, v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k)
    summary, maps = evaluate_binary_tiny(model, dataset, device='cpu', epoch=1, capture_maps=True)
    assert summary['metrics']['valid_pixels'] == 196608 and len(maps) == 4
    assert summary == evaluate_binary_tiny(model, dataset, device='cpu', epoch=1)[0]
    assert all(p.grad is None for p in model.parameters()) and not model.training
    buffer = BytesIO()  # RAM-only serialization fixture; NOT a candidate/checkpoint on disk.
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = build_binary_baseline()
    restored.load_state_dict(torch.load(buffer, weights_only=True), strict=True)
    assert evaluate_binary_tiny(restored, dataset, device='cpu', epoch=1)[0] == summary


def test_nan_gradient_stops_before_optimizer_step(dataset, monkeypatch):
    model = build_binary_baseline()
    optimizer = build_binary_optimizer(model)
    stepped = []
    monkeypatch.setattr(optimizer, 'step', lambda *a, **k: stepped.append(True))
    handle = model.head.weight.register_hook(lambda gradient: torch.full_like(gradient, float('nan')))
    try:
        with pytest.raises(ValueError, match='gradients'):
            train_binary_epoch(model, dataset, BinaryMaskedLoss(), optimizer, device='cpu', epoch=1)
        assert not stepped and all(p.grad is None for p in model.parameters())
    finally:
        handle.remove()


def test_metadata_partition_or_subset_poison_rejected_without_reading_heldout(dataset):
    original_ids, partition = dataset.sample_ids, dataset.partition
    try:
        dataset.sample_ids = tuple(reversed(dataset.sample_ids))
        with pytest.raises(ValueError): assert_binary_dataset(dataset)
        dataset.sample_ids = original_ids
        dataset.partition = 'test'  # Metadata poison only, no test item fetched.
        with pytest.raises(ValueError): assert_binary_dataset(dataset)
    finally:
        dataset.sample_ids, dataset.partition = original_ids, partition


def test_eager_cuda_fp32_binary_training_in_approved_gpu_environment():
    python = ROOT / '.venv-gpu/Scripts/python.exe'
    assert python.is_file()
    code = '''
import json,torch
from backend.app.ai.mock_binary_diagnostic import build_binary_baseline,build_binary_optimizer,BinaryMaskedLoss,train_binary_epoch,evaluate_binary_tiny
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from scripts.run_mock_tiny_diagnostics import ORIGINAL,ROOT,verify_reference
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
assert torch.cuda.is_available() and '3050' in torch.cuda.get_device_name(0)
data=verify_reference(json.loads(ORIGINAL.read_text(encoding='utf-8')),MockDatasetSource(ROOT/'Data/Mock_Data'))
model=build_binary_baseline().to('cuda')
optimizer=build_binary_optimizer(model)
torch.cuda.reset_peak_memory_stats()
train=train_binary_epoch(model,data,BinaryMaskedLoss(),optimizer,device='cuda',epoch=1)
summary,maps=evaluate_binary_tiny(model,data,device='cuda',epoch=1,capture_maps=True)
assert train['optimizer_steps']==4 and train['finite_gradient_parameter_tensors']==92
assert summary['metrics']['valid_pixels']==196608 and len(maps)==4
assert all(p.dtype==torch.float32 and p.grad is None for p in model.parameters())
assert all(m['foreground_probability'].shape==(256,256) for m in maps)
print(json.dumps({'steps':4,'finite_gradient_tensors':92,'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved()}))
'''
    process = subprocess.run([str(python), '-c', code], cwd=ROOT,
        env=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8'), capture_output=True, text=True, timeout=180)
    assert process.returncode == 0, process.stdout + process.stderr
    evidence = json.loads(process.stdout.strip().splitlines()[-1])
    assert evidence['steps'] == 4 and evidence['peak_allocated'] > 0

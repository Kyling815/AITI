"""Actual approved tiny TRAIN loader/model; no held-out quality measurements."""

import json
import os
from pathlib import Path
import subprocess

import pytest
import torch

from backend.app.ai.mock_model_baseline import build_mock_baseline, tensor_sha256
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from backend.app.ai.mock_tiny_overfit import evaluate_tiny_train
from backend.app.ai.mock_tiny_weighted_retry import WeightedTinyLoss, train_weighted_tiny_epoch, evaluate_weighted_tiny
from backend.app.ai.mock_training_loop import build_mock_optimizer
from scripts.run_mock_tiny_diagnostics import verify_reference, ORIGINAL

ROOT = Path(__file__).resolve().parents[1]
IDS = ('fabric_001_01c8405588fe8435ecc0', 'fabric_001_0ca688aa0f42449a856c',
    'fabric_002_0ba5234adee2e8dfdbea', 'fabric_001_53791037d53d03429a13')


@pytest.fixture(scope='module')
def dataset():
    source = MockDatasetSource(ROOT / 'Data/Mock_Data')
    reference = json.loads(ORIGINAL.read_text(encoding='utf-8'))
    return verify_reference(reference, source)


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_exact_actual_inputs_masks_validity_and_no_augmentation(dataset, monkeypatch):
    monkeypatch.setattr(dataset.source, 'dataset', lambda *a, **k: pytest.fail('No held-out partition factory'))
    assert dataset.sample_ids == IDS
    first = [dataset[i] for i in range(4)]
    dataset.set_epoch(100)
    for i, item in enumerate(first):
        other = dataset[i]
        assert item['image'].shape == (3, 256, 256) and item['image'].dtype == torch.float32
        assert 0 <= item['image'].min() <= item['image'].max() <= 1
        assert item['valid_pixels'].sum() == 49152
        assert not other['augmentation_applied']
        for field in ('image', 'mask', 'valid_pixels'):
            assert torch.equal(item[field], other[field])
    assert [int(((x['mask'] != 0) & x['valid_pixels']).sum()) for x in first] == [0, 85, 1024, 53]


def test_actual_initialization_only_loss_differs_and_cpu_step_is_finite(dataset):
    model = build_mock_baseline(seed=42)
    original, _ = evaluate_tiny_train(model, dataset, device='cpu')
    weighted, rows, _ = evaluate_weighted_tiny(model, dataset, device='cpu', epoch=0)
    assert weighted['metrics'] == original['metrics'] and weighted['per_image'] == original['per_image']
    assert weighted['foreground_dice_loss'] == original['foreground_dice_loss']
    assert weighted['cross_entropy'] != original['cross_entropy']
    assert len(rows) == 4 and all(row['ce_class_weighted'] for row in rows)
    before = {k: tensor_sha256(v) for k, v in model.state_dict().items()}
    optimizer = build_mock_optimizer(model)
    train = train_weighted_tiny_epoch(model, dataset, WeightedTinyLoss(), optimizer, device='cpu', epoch=1)
    assert train['optimizer_steps'] == 4 and train['finite_gradient_parameter_tensors'] == 92
    assert [g['lr'] for g in optimizer.param_groups] == [3e-5, 3e-4]
    assert all(g['weight_decay'] == 0.01 for g in optimizer.param_groups)
    assert tensor_sha256(model.head.weight) != before['head.weight']
    assert all(tensor_sha256(v) == before[k] for k, v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k)
    assert evaluate_weighted_tiny(model, dataset, device='cpu', epoch=1)[0] == evaluate_weighted_tiny(model, dataset, device='cpu', epoch=1)[0]
    assert not model.training and all(p.grad is None for p in model.parameters())


def test_wrong_loss_and_mutated_partition_fail_closed(dataset):
    model = build_mock_baseline()
    optimizer = build_mock_optimizer(model)
    with pytest.raises(ValueError, match='Fixed weighted'):
        train_weighted_tiny_epoch(model, dataset, torch.nn.CrossEntropyLoss(), optimizer, device='cpu', epoch=1)
    old = dataset.partition
    try:
        dataset.partition = 'validation'  # Poison metadata; no held-out image read.
        with pytest.raises(ValueError, match='TRAIN-only'):
            evaluate_weighted_tiny(model, dataset, device='cpu', epoch=0)
    finally:
        dataset.partition = old


def test_actual_eager_cuda_fp32_weighted_step_in_separate_gpu_environment():
    python = ROOT / '.venv-gpu/Scripts/python.exe'
    assert python.is_file(), 'Approved GPU environment required; no fallback/skip'
    code = '''
import gc,json,torch,weakref
from backend.app.ai.mock_model_baseline import build_mock_baseline
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from backend.app.ai.mock_tiny_weighted_retry import WeightedTinyLoss,train_weighted_tiny_epoch,evaluate_weighted_tiny
from backend.app.ai.mock_training_loop import build_mock_optimizer
from scripts.run_mock_tiny_diagnostics import verify_reference,ORIGINAL,ROOT
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
assert torch.cuda.is_available() and '3050' in torch.cuda.get_device_name(0)
dataset=verify_reference(json.loads(ORIGINAL.read_text(encoding='utf-8')),MockDatasetSource(ROOT/'Data/Mock_Data'))
model=build_mock_baseline(seed=42).to('cuda')
criterion=WeightedTinyLoss().to('cuda')
optimizer=build_mock_optimizer(model)
torch.cuda.reset_peak_memory_stats()
result=train_weighted_tiny_epoch(model,dataset,criterion,optimizer,device='cuda',epoch=1)
summary,rows,visuals=evaluate_weighted_tiny(model,dataset,device='cuda',epoch=1)
assert result['optimizer_steps']==4 and result['finite_gradient_parameter_tensors']==92
assert all(p.dtype==torch.float32 for p in model.parameters())
assert len(rows)==4 and summary['metrics']['valid_pixels']==196608
assert all(p.grad is None for p in model.parameters())
print(json.dumps({'optimizer_steps':4,'gradient_tensors':92,'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved()}))
'''
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8')
    process = subprocess.run([str(python), '-c', code], cwd=ROOT, env=env,
        capture_output=True, text=True, timeout=180)
    assert process.returncode == 0, process.stdout + process.stderr
    evidence = json.loads(process.stdout.strip().splitlines()[-1])
    assert evidence['optimizer_steps'] == 4 and evidence['peak_allocated'] > 0

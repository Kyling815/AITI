"""Actual four approved TRAIN samples; observation only, no optimizer updates."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from backend.app.ai.mock_binary_diagnostic import build_binary_baseline
from backend.app.ai.mock_decoder_head_diagnostics import inspect_sample, state_digest, ReplayMismatch
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from scripts.run_mock_tiny_diagnostics import ORIGINAL, verify_reference
from scripts.run_mock_decoder_head_diagnostics import authenticated_reference

ROOT = Path(__file__).resolve().parents[1]
FIDELITY_FIXTURE = {'status': 'PASS', 'epochs_verified': 101}  # Software fixture only, NOT scientific replay evidence.


@pytest.fixture(scope='module')
def dataset():
    return verify_reference(json.loads(ORIGINAL.read_text(encoding='utf-8')),
        MockDatasetSource(ROOT / 'Data/Mock_Data'))


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_authenticated_phase5e_is_immutable_failed_reference():
    r = authenticated_reference()
    assert r['epochs_used'] == 100 and r['optimizer_steps'] == 400 and not r['overfit_succeeded']


def test_actual_cpu_good_and_ng_raw_logits_features_skip_path_and_gradients(dataset):
    model = build_binary_baseline()
    # Existing .grad must survive autograd.grad; not merely None after zero_grad.
    model.head.bias.grad = torch.tensor([7., -3.])
    model.train()
    modes = [m.training for m in model.modules()]
    before, grad_before = state_digest(model), state_digest(model, gradients=True)
    for index, raw in enumerate(DataLoader(dataset, batch_size=1, shuffle=False)):
        row, logits = inspect_sample(model, raw, split_sha256=dataset.source.split_sha256,
            device='cpu', epoch=0, fidelity=FIDELITY_FIXTURE, gradients=index != 0)
        assert logits.shape == (1, 2, 256, 256) and logits.dtype == np.float32
        assert row['head_input']['shape'] == [1, 16, 256, 256]
        assert row['non_mutating_verified'] and row['structural_audit']['skip_paths_require_grad']
        assert [x['output_shape'][-2:] for x in row['spatial_path']] == [[16,16],[32,32],[64,64],[128,128],[256,256]]
        assert row['head_algebra_max_abs_error'] < 1e-5
        if index:
            assert len(row['gradients']['groups']) == 5
            assert row['gradients']['optimizer_updates'] == 0
            assert row['gradients']['groups']['head_defect_channel']['combined']['finite']
            assert 'ce_gt_non_gt_partition' in row['gradients']
        else:
            assert row['gradients'] is None
            assert row['logit_statistics']['raw_logit_margin']['gt_foreground']['count'] == 0
    assert state_digest(model) == before and state_digest(model, gradients=True) == grad_before
    assert [m.training for m in model.modules()] == modes


def test_fidelity_failure_stops_before_actual_forward(dataset):
    model = build_binary_baseline()
    raw = next(iter(DataLoader(dataset, batch_size=1)))
    calls = []
    handle = model.register_forward_hook(lambda *args: calls.append(True))
    try:
        with pytest.raises(ReplayMismatch):
            inspect_sample(model, raw, split_sha256=dataset.source.split_sha256,
                device='cpu', epoch=0, fidelity={'status': 'REPLAY MISMATCH'}, gradients=False)
        assert not calls
    finally:
        handle.remove()


def test_hook_exception_restores_mode_grad_rng_and_hook_inventory(dataset, monkeypatch):
    from backend.app.ai import mock_decoder_head_diagnostics as module
    model = build_binary_baseline().train()
    raw = next(iter(DataLoader(dataset, batch_size=1)))
    modes = [m.training for m in model.modules()]
    before = state_digest(model)
    monkeypatch.setattr(module, 'activation_stats', lambda *a, **k: (_ for _ in ()).throw(ValueError('fixture stop')))
    with pytest.raises(ValueError, match='fixture stop'):
        inspect_sample(model, raw, split_sha256=dataset.source.split_sha256,
            device='cpu', epoch=0, fidelity=FIDELITY_FIXTURE, gradients=False)
    assert state_digest(model) == before and [m.training for m in model.modules()] == modes
    assert all(not m._forward_hooks for m in model.modules())


def test_actual_eager_cuda_non_mutating_gradient_diagnostic(dataset):
    code = '''
import json,torch
from torch.utils.data import DataLoader
from backend.app.ai.mock_binary_diagnostic import build_binary_baseline
from backend.app.ai.mock_decoder_head_diagnostics import inspect_sample,state_digest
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
raw=list(DataLoader(data,batch_size=1,shuffle=False))[1]
model=build_binary_baseline().to('cuda')
before=state_digest(model)
torch.cuda.reset_peak_memory_stats()
row,logits=inspect_sample(model,raw,split_sha256=data.source.split_sha256,device='cuda',epoch=0,
 fidelity={'status':'PASS','epochs_verified':101},gradients=True)
assert row['non_mutating_verified'] and state_digest(model)==before and logits.shape==(1,2,256,256)
assert all(p.grad is None and p.dtype==torch.float32 for p in model.parameters())
assert len(row['gradients']['groups'])==5 and row['gradients']['optimizer_updates']==0
print(json.dumps({'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved(),'non_mutating':True}))
'''
    process = subprocess.run([str(ROOT / '.venv-gpu/Scripts/python.exe'), '-c', code],
        cwd=ROOT, env=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8'),
        capture_output=True, text=True, timeout=240)
    assert process.returncode == 0, process.stdout + process.stderr
    assert json.loads(process.stdout.strip().splitlines()[-1])['non_mutating']


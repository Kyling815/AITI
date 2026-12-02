"""Phase5H actual TRAIN loader/model CPU + eager CUDA read-only integration."""
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from backend.app.ai.mock_final_relu_ablation import build_identity_baseline,forward_identity
from backend.app.ai.mock_foreign_failure_diagnostics import inspect_spatial,resize_audit
from backend.app.ai.mock_decoder_head_diagnostics import state_digest
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from scripts.run_mock_tiny_diagnostics import ORIGINAL,verify_reference
from tests.test_mock_foreign_failure_diagnostics import fidelity
from scripts.run_mock_foreign_failure_diagnostics import authenticated_phase5g

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope='module')
def dataset():
    return verify_reference(json.loads(ORIGINAL.read_text(encoding='utf-8')),MockDatasetSource(ROOT/'Data/Mock_Data'))


def test_approved_phase5g_reference_authenticated_and_all_history_present():
    report,result=authenticated_phase5g()
    assert len(result['history'])==101 and result['optimizer_steps']==400
    assert result['history'][86]['per_image'][-1]['dice']==pytest.approx(.4819277108433735)
    assert not result['overfit_succeeded'] and report['release_governance']['phase6_started'] is False


def test_actual_cpu_loader_preserves_fp32_normalization_valid_and_masks(dataset):
    from PIL import Image
    model=build_identity_baseline()
    for raw in DataLoader(dataset,batch_size=1,shuffle=False):
        before=raw['mask'].clone()
        with torch.no_grad():logits,batch,target=forward_identity(model,raw,dataset.source.split_sha256,'cpu')
        assert logits.shape==(1,2,256,256) and torch.isfinite(logits).all()
        assert batch.valid_pixels.sum()==49152 and torch.equal(raw['mask'],before)
    for i,(sample,source) in enumerate(dataset.records):
        if sample.label=='normal':continue
        mask=np.asarray(Image.open(dataset.source.root/sample.mask_path))>0
        row,mapped=resize_audit(mask,dataset[i]['mask'].numpy()>0)
        assert row['source_area']>0 and (mapped>0).sum()==(dataset[i]['mask']>0).sum()


def test_actual_cpu_readonly_region_multiscale_and_gradient_contract(dataset):
    model=build_identity_baseline()
    raw=list(DataLoader(dataset,batch_size=1,shuffle=False))[3]
    before=state_digest(model)
    # Test-only fidelity fixture exercises software; NOT accepted replay evidence or quality interpretation.
    row,arrays=inspect_spatial(model,raw,split_sha256=dataset.source.split_sha256,device='cpu',epoch=0,fidelity=fidelity())
    assert row['non_mutating_verified'] and row['identity_transmission_verified']
    assert len(row['multiscale'])==10
    assert [x['spatial_hw'] for x in row['multiscale'].values()]==[[128,128],[64,64],[32,32],[16,16],[8,8],[16,16],[32,32],[64,64],[128,128],[256,256]]
    assert sum(x['pixel_count'] for x in row['regions']['groups'].values())==49152
    assert arrays['prehead'].shape==(16,256,256) and arrays['raw_logits'].shape==(2,256,256)
    assert row['gradient_attribution']['gradient_partition_verified'] and state_digest(model)==before
    assert all(p.grad is None for p in model.parameters())


def test_actual_eager_cuda_readonly_regions_and_chain_rule():
    code='''
import json,torch
from torch.utils.data import DataLoader
from backend.app.ai.mock_final_relu_ablation import build_identity_baseline
from backend.app.ai.mock_foreign_failure_diagnostics import inspect_spatial
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from scripts.run_mock_tiny_diagnostics import ROOT,ORIGINAL,verify_reference
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
assert torch.cuda.is_available() and '3050' in torch.cuda.get_device_name(0)
proof=dict(status='PASS',epochs_verified=101,all_epoch_summaries=True,sampler_order=True,epoch0=True,six_snapshots=True,final_confusion_and_per_image=True,raw_logits_and_statistics=True)
data=verify_reference(json.loads(ORIGINAL.read_text(encoding='utf-8')),MockDatasetSource(ROOT/'Data/Mock_Data'))
model=build_identity_baseline().to('cuda')
raw=list(DataLoader(data,batch_size=1,shuffle=False))[3]
row,arrays=inspect_spatial(model,raw,split_sha256=data.source.split_sha256,device='cuda',epoch=0,fidelity=proof)
assert row['non_mutating_verified'] and row['gradient_attribution']['gradient_partition_verified']
assert all(p.grad is None and p.dtype==torch.float32 for p in model.parameters())
assert arrays['raw_logits'].shape==(2,256,256)
print(json.dumps({'eager_cuda_fp32':True,'optimizer_updates':0,'gradient_partition_verified':True}))
'''
    process=subprocess.run([str(ROOT/'.venv-gpu/Scripts/python.exe'),'-c',code],cwd=ROOT,
        env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'),capture_output=True,text=True,timeout=240)
    assert process.returncode==0,process.stdout+process.stderr
    assert json.loads(process.stdout.strip().splitlines()[-1])['gradient_partition_verified']


"""Actual four TRAIN images; CPU/CUDA Identity variant, no held-out scoring."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from backend.app.ai.mock_binary_diagnostic import build_binary_baseline,forward_binary
from backend.app.ai.mock_binary_dice_retry import DiceHeavyLoss
from backend.app.ai.mock_final_relu_ablation import (
    build_identity_baseline,initialization_control,build_identity_optimizer,
    forward_identity,train_identity_epoch,evaluate_identity_tiny,inspect_identity,
)
from backend.app.ai.mock_decoder_head_diagnostics import state_digest
from backend.app.ai.mock_model_baseline import build_mock_baseline
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from backend.app.ai.dense_feature_extractor import SharedDenseResNet18
from scripts.run_mock_tiny_diagnostics import ORIGINAL,verify_reference

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope='module')
def dataset():
    return verify_reference(json.loads(ORIGINAL.read_text(encoding='utf-8')),MockDatasetSource(ROOT/'Data/Mock_Data'))


def test_actual_initialization_against_phase5e_nine_and_registered_anomaly():
    model,baseline,nine=build_identity_baseline(),build_binary_baseline(),build_mock_baseline(seed=42)
    config=json.loads((ROOT/'storage/metadata/fabric_registry.json').read_text(encoding='utf-8'))['shared_backbone']
    with torch.random.fork_rng(devices=[]):
        anomaly=SharedDenseResNet18(backbone_version=config['backbone_version'],device='cpu',
            use_pretrained_weights=True,adapter_path=str(ROOT/config['adapter_path']))
    proof=initialization_control(model,baseline,nine,[anomaly.model,anomaly.adapter])
    assert all(proof['independent_parameter_storage'].values())
    assert proof['only_structural_difference']==[['decoder.4.layers.5','ReLU','Identity']]
    assert torch.equal(model.head.bias,baseline.head.bias)
    model.encoder.conv1.weight=baseline.encoder.conv1.weight
    with pytest.raises(ValueError,match='storage'):
        initialization_control(model,baseline,nine,[anomaly.model,anomaly.adapter])


def test_same_initial_groupnorm_only_identity_mapping_changes_head_input(dataset):
    new,old=build_identity_baseline(),build_binary_baseline()
    raw=next(iter(DataLoader(dataset,batch_size=1,shuffle=False)))
    values={}
    handles=[]
    for label,model in [('new',new),('old',old)]:
        handles.append(model.decoder[4].layers[4].register_forward_hook(lambda m,a,o,label=label: values.__setitem__(label+'_gn',o.detach().clone())))
        handles.append(model.head.register_forward_pre_hook(lambda m,a,label=label: values.__setitem__(label+'_head',a[0].detach().clone())))
    try:
        with torch.no_grad():
            logits,batch,target=forward_identity(new,raw,dataset.source.split_sha256,'cpu')
            forward_binary(old,raw,dataset.source.split_sha256,'cpu')
        assert torch.equal(values['new_gn'],values['old_gn'])
        assert torch.equal(values['new_head'],values['new_gn'])
        assert torch.equal(values['old_head'],values['old_gn'].relu())
        assert logits.shape==(1,2,256,256) and logits.dtype==torch.float32
        assert batch.valid_pixels.sum()==49152 and target.sum()==0
        assert all(torch.equal(raw[k],getattr(batch,{'valid_pixels':'valid_pixels'}.get(k,k))) for k in ('image','mask','valid_pixels'))
    finally:
        for handle in handles:handle.remove()


def test_actual_cpu_loss_step_identity_gradient_and_state_preservation(dataset):
    model=build_identity_baseline()
    optimizer=build_identity_optimizer(model)
    before=state_digest(model)
    train=train_identity_epoch(model,dataset,DiceHeavyLoss(),optimizer,device='cpu',epoch=1)
    assert train['optimizer_steps']==4 and train['finite_gradient_parameter_tensors']==92
    assert state_digest(model)!=before
    summary,_=evaluate_identity_tiny(model,dataset,device='cpu',epoch=1)
    assert summary['metrics']['valid_pixels']==196608
    raw=list(DataLoader(dataset,batch_size=1,shuffle=False))[1]
    model.head.bias.grad=torch.tensor([2.,-1.])
    state,grad=state_digest(model),state_digest(model,gradients=True)
    row,raw_logits=inspect_identity(model,raw,split_sha256=dataset.source.split_sha256,device='cpu',epoch=1,gradients=True)
    assert row['gradients']['same_activation_tensor'] and row['gradients']['identity_gradient_exactly_equal']
    assert row['gradients']['groupnorm_output']==row['gradients']['head_input']
    assert row['gradients']['groupnorm_output']['gt_foreground']['l2_norm']>0
    assert raw_logits.shape==(1,2,256,256) and raw_logits.dtype==np.float32
    assert state_digest(model)==state and state_digest(model,gradients=True)==grad


def test_nan_gradient_fail_closed_before_step(dataset,monkeypatch):
    model=build_identity_baseline();optimizer=build_identity_optimizer(model)
    called=[];monkeypatch.setattr(optimizer,'step',lambda *a,**k:called.append(True))
    hook=model.head.weight.register_hook(lambda g:torch.full_like(g,float('nan')))
    try:
        with pytest.raises(ValueError,match='gradients'):
            train_identity_epoch(model,dataset,DiceHeavyLoss(),optimizer,device='cpu',epoch=1)
        assert not called and all(p.grad is None for p in model.parameters())
    finally:hook.remove()


def test_actual_eager_cuda_fp32_step_and_identity_gradient_transmission():
    code='''
import json,torch
from torch.utils.data import DataLoader
from backend.app.ai.mock_final_relu_ablation import build_identity_baseline,build_identity_optimizer,train_identity_epoch,evaluate_identity_tiny,inspect_identity
from backend.app.ai.mock_binary_dice_retry import DiceHeavyLoss
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from scripts.run_mock_tiny_diagnostics import ROOT,ORIGINAL,verify_reference
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
assert torch.cuda.is_available() and '3050' in torch.cuda.get_device_name(0)
data=verify_reference(json.loads(ORIGINAL.read_text(encoding='utf-8')),MockDatasetSource(ROOT/'Data/Mock_Data'))
model=build_identity_baseline().to('cuda');opt=build_identity_optimizer(model)
train=train_identity_epoch(model,data,DiceHeavyLoss(),opt,device='cuda',epoch=1)
assert train['optimizer_steps']==4 and train['finite_gradient_parameter_tensors']==92
for raw in list(DataLoader(data,batch_size=1,shuffle=False))[1:]:
 row,logits=inspect_identity(model,raw,split_sha256=data.source.split_sha256,device='cuda',epoch=1,gradients=True)
 assert row['non_mutating_verified'] and row['gradients']['identity_gradient_exactly_equal']
 assert row['gradients']['groupnorm_output']['gt_foreground']['l2_norm']>0
assert all(p.dtype==torch.float32 and p.grad is None for p in model.parameters())
print(json.dumps({'eager_cuda_fp32':True,'steps':4,'identity_gradient_transmission':True}))
'''
    process=subprocess.run([str(ROOT/'.venv-gpu/Scripts/python.exe'),'-c',code],cwd=ROOT,
        env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'),capture_output=True,text=True,timeout=240)
    assert process.returncode==0,process.stdout+process.stderr
    assert json.loads(process.stdout.strip().splitlines()[-1])['identity_gradient_transmission']


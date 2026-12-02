"""Actual TRAIN/VAL loader software verification; post_test_development=true. No TEST pixels."""
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import Mock
import pytest
import torch
from backend.app.ai.mock_balanced_ce import BalancedCELoss,epoch_balanced,bn_snapshot
from backend.app.ai.mock_mvp_training import (
    Phase6MockSource,build_mvp,make_mvp_loader,state_digest,
)
from backend.app.ai.mock_training_loop import build_mock_optimizer
ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope='module')
def source():return Phase6MockSource(ROOT/'Data/Mock_Data')


def test_source_train_val_only_and_test_id_rejected(source):
    assert len(source.records)==210
    assert len(source.dataset('train'))==172 and len(source.dataset('validation'))==38
    with pytest.raises(ValueError,match='TEST'):source.dataset('test')
    test_id=next(k for k,v in source.split['assignments'].items() if v=='test')
    with pytest.raises(ValueError,match='TEST'):source.check_sample(test_id,'train')


def test_cpu_actual_training_and_deterministic_immutable_validation(source):
    model=build_mvp();optimizer=build_mock_optimizer(model)
    assert [g['lr'] for g in optimizer.param_groups]==[3e-5,3e-4]
    assert all(g['weight_decay']==.01 for g in optimizer.param_groups)
    before=state_digest(model)
    result=epoch_balanced(model,make_mvp_loader(source.dataset('train'),epoch=1),device='cpu',epoch=1,
        optimizer=optimizer,max_batches=1)
    assert result['optimizer_steps']==1 and result['finite_gradient_parameter_tensors']==92
    assert state_digest(model)!=before and result['normalization_count']==1
    before=state_digest(model)
    a=epoch_balanced(model,make_mvp_loader(source.dataset('validation'),epoch=1),device='cpu',epoch=1,max_batches=1)
    b=epoch_balanced(model,make_mvp_loader(source.dataset('validation'),epoch=1),device='cpu',epoch=1,max_batches=1)
    assert a==b and state_digest(model)==before and a['validation_no_grad_verified']
    assert len(a['metrics']['confusion_matrix'])==9 and a['post_test_development']


@pytest.mark.parametrize('fault',['nan_loss','inf_loss','nan_logits','inf_logits','nan_grad','inf_grad',
    'mask','valid_pixels','normalization','metadata','source_after_forward','test_id','bn','lr'])
def test_fail_before_update(source,monkeypatch,fault):
    model=build_mvp();loader=make_mvp_loader(source.dataset('train'),epoch=1)
    optimizer=build_mock_optimizer(model);step=Mock();monkeypatch.setattr(optimizer,'step',step)
    criterion=BalancedCELoss();handle=None
    if fault in ('nan_loss','inf_loss'):
        original=criterion.components
        def changed(*a):
            row=original(*a);row['total']=row['total']*float('nan' if fault=='nan_loss' else 'inf');return row
        monkeypatch.setattr(criterion,'components',changed)
    elif fault in ('nan_logits','inf_logits'):
        handle=model.head.register_forward_hook(lambda m,a,out:out*float('nan' if fault=='nan_logits' else 'inf'))
    elif fault in ('nan_grad','inf_grad'):
        handle=model.head.weight.register_hook(lambda g:torch.full_like(g,float('nan' if fault=='nan_grad' else 'inf')))
    elif fault=='normalization':
        handle=model.encoder.conv1.register_forward_pre_hook(lambda m,a:((a[0]-model.rgb_mean)/model.rgb_std,))
    elif fault=='bn':
        def mutate(m,a,out):
            with torch.no_grad():model.encoder.bn1.running_mean.add_(1)
        handle=model.head.register_forward_hook(mutate)
    elif fault in ('mask','valid_pixels','test_id'):
        original=type(loader.dataset).__getitem__
        def changed(self,index):
            row=original(self,index)
            if fault=='mask':row['mask'][1,1]=99
            elif fault=='valid_pixels':row['valid_pixels'][:]=False
            else:row['sample_id']=next(k for k,v in source.split['assignments'].items() if v=='test')
            return row
        monkeypatch.setattr(type(loader.dataset),'__getitem__',changed)
    elif fault=='metadata':monkeypatch.setattr(source,'check_metadata',Mock(side_effect=ValueError('Manifest/split changed')))
    elif fault=='source_after_forward':
        original=source.check_sample;calls=[]
        def changed(*a):
            calls.append(1)
            if len(calls)>=2:raise ValueError('Source mask mutation')
            return original(*a)
        monkeypatch.setattr(source,'check_sample',changed)
    elif fault=='lr':optimizer.param_groups[0]['lr']=.1
    try:
        with pytest.raises(ValueError):epoch_balanced(model,loader,device='cpu',epoch=1,optimizer=optimizer,
            criterion=criterion,max_batches=1)
        step.assert_not_called()
    finally:
        if handle:handle.remove()


def test_eager_cuda_balanced_loss_training_and_validation_software_only():
    code='''
import json,torch,gc
from pathlib import Path
from backend.app.ai.mock_balanced_ce import epoch_balanced
from backend.app.ai.mock_mvp_training import Phase6MockSource,build_mvp,make_mvp_loader
from backend.app.ai.mock_training_loop import build_mock_optimizer
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
assert torch.cuda.is_available() and '3050' in torch.cuda.get_device_name(0)
source=Phase6MockSource(Path('Data/Mock_Data'));model=build_mvp().to('cuda');opt=build_mock_optimizer(model)
torch.cuda.reset_peak_memory_stats()
train=epoch_balanced(model,make_mvp_loader(source.dataset('train'),epoch=1),device='cuda',epoch=1,optimizer=opt,max_batches=1)
val=epoch_balanced(model,make_mvp_loader(source.dataset('validation'),epoch=1),device='cuda',epoch=1,max_batches=1)
assert train['optimizer_steps']==1 and train['finite_gradient_parameter_tensors']==92
assert val['validation_no_grad_verified'] and val['normalization_count']==1
assert train['post_test_development'] and not train['test_evaluated']
assert all(p.dtype==torch.float32 for p in model.parameters())
print(json.dumps({'eager_cuda_fp32':True,'post_test_development':True,'peak_allocated':torch.cuda.max_memory_allocated(),
 'peak_reserved':torch.cuda.max_memory_reserved(),'test_evaluated':False}))
del model,opt;gc.collect();torch.cuda.empty_cache()
'''
    process=subprocess.run([str(ROOT/'.venv-gpu/Scripts/python.exe'),'-c',code],cwd=ROOT,
        env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'),capture_output=True,text=True,timeout=240)
    assert process.returncode==0,process.stdout+process.stderr
    assert json.loads(process.stdout.strip().splitlines()[-1])['eager_cuda_fp32']

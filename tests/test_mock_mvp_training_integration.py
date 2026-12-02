"""Actual full-catalog TRAIN/VALIDATION source; CPU/CUDA one-batch software only."""
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import Mock
import pytest
import torch
from backend.app.ai.mock_mvp_training import (
    Phase6MockSource,build_mvp,make_mvp_loader,epoch_mvp,forward_mvp,state_digest,
)
from backend.app.ai.mock_training_loop import MockMaskedLoss,build_mock_optimizer
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope='module')
def source():
    return Phase6MockSource(ROOT/'Data/Mock_Data')


def test_source_no_test_loader_no_legacy_full_pixel_audit(monkeypatch):
    monkeypatch.setattr(MockDatasetSource,'__init__',Mock(side_effect=AssertionError('Legacy full-pixel audit forbidden in Phase6 pipeline')))
    src=Phase6MockSource(ROOT/'Data/Mock_Data')
    assert len(src.records)==210 and len(src.dataset('train'))==172 and len(src.dataset('validation'))==38
    assert all(s.split in ('train','validation') for s,_ in src.records)
    with pytest.raises(ValueError,match='TEST'):src.dataset('test')
    test_id=next(k for k,v in src.split['assignments'].items() if v=='test')
    with pytest.raises(ValueError,match='TEST'):src.check_sample(test_id,'train')


def test_deterministic_train_order_and_approved_augmentation_no_test(source):
    train=source.dataset('train');val=source.dataset('validation')
    a=make_mvp_loader(train,epoch=3);b=make_mvp_loader(train,epoch=3)
    assert list(iter(a.sampler))==list(iter(b.sampler))
    assert a.generator.initial_seed()==45 and train.config.train_augmentation
    # Iterating a.sampler above consumes its generator. Compare two FRESH loaders.
    raw=next(iter(make_mvp_loader(train,epoch=3)));again=next(iter(make_mvp_loader(train,epoch=3)))
    assert torch.equal(raw['image'],again['image']) and torch.equal(raw['mask'],again['mask'])
    assert raw['augmentation_applied'][0]
    validation=next(iter(make_mvp_loader(val,epoch=3)))
    assert not validation['augmentation_applied'][0] and validation['valid_pixels'].sum()==49152


def test_actual_cpu_one_batch_train_validation_and_independence(source):
    model=build_mvp();train=source.dataset('train');val=source.dataset('validation')
    before=state_digest(model);bn={k:v.clone() for k,v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
    result=epoch_mvp(model,make_mvp_loader(train,epoch=1),device='cpu',epoch=1,
                     optimizer=build_mock_optimizer(model),max_batches=1)
    assert result['optimizer_steps']==1 and result['finite_gradient_parameter_tensors']==92
    assert state_digest(model)!=before and len(result['metrics']['confusion_matrix'])==9
    assert all(torch.equal(model.state_dict()[k],v) for k,v in bn.items())
    before=state_digest(model);model.head.bias.grad=torch.ones(9);grad=state_digest(model,gradients=True)
    first=epoch_mvp(model,make_mvp_loader(val,epoch=1),device='cpu',epoch=1,max_batches=1)
    second=epoch_mvp(model,make_mvp_loader(val,epoch=1),device='cpu',epoch=1,max_batches=1)
    assert first==second and first['validation_no_grad_verified'] and first['optimizer_steps']==0
    assert state_digest(model)==before and state_digest(model,gradients=True)==grad


@pytest.mark.parametrize('fault',['nan_loss','inf_loss','nan_logits','inf_logits','nan_grad','inf_grad','mask','valid_pixels','normalization','metadata','source_after_forward','test_id','weighted_loss'])
def test_fail_closed_before_optimizer_update(source,monkeypatch,fault):
    model=build_mvp();dataset=source.dataset('train');loader=make_mvp_loader(dataset,epoch=1)
    optimizer=build_mock_optimizer(model);step=Mock();monkeypatch.setattr(optimizer,'step',step)
    criterion=MockMaskedLoss();handle=None
    if fault in ('nan_loss','inf_loss'):
        original=criterion.components
        def bad_components(*args):
            row=original(*args);row['total']=row['total']*float('nan' if fault=='nan_loss' else 'inf');return row
        monkeypatch.setattr(criterion,'components',bad_components)
    elif fault in ('nan_logits','inf_logits'):
        handle=model.head.register_forward_hook(lambda m,a,out:out*float('nan' if fault=='nan_logits' else 'inf'))
    elif fault in ('nan_grad','inf_grad'):
        handle=model.head.weight.register_hook(lambda g:torch.full_like(g,float('nan' if fault=='nan_grad' else 'inf')))
    elif fault=='normalization':
        handle=model.encoder.conv1.register_forward_pre_hook(lambda m,a:((a[0]-model.rgb_mean)/model.rgb_std,))
    elif fault in ('mask','valid_pixels','test_id'):
        original=type(dataset).__getitem__
        def changed(self,index):
            raw=original(self,index)
            if fault=='mask':raw['mask'][0,0]=99
            elif fault=='valid_pixels':raw['valid_pixels'][:]=False
            else:raw['sample_id']=next(k for k,v in source.split['assignments'].items() if v=='test')
            return raw
        monkeypatch.setattr(type(dataset),'__getitem__',changed)
    elif fault=='metadata':
        monkeypatch.setattr(source,'check_metadata',Mock(side_effect=ValueError('Manifest/split mismatch')))
    elif fault=='source_after_forward':
        original=source.check_sample;calls=[]
        def changed(*a):
            calls.append(True)
            if len(calls)>=2:raise ValueError('Source mask modified before update')
            return original(*a)
        monkeypatch.setattr(source,'check_sample',changed)
    else:criterion=MockMaskedLoss([1]*9)
    try:
        with pytest.raises(ValueError):epoch_mvp(model,loader,device='cpu',epoch=1,optimizer=optimizer,criterion=criterion,max_batches=1)
        step.assert_not_called()
    finally:
        if handle:handle.remove()


def test_sampler_seed_must_match_epoch_before_any_update(source):
    model=build_mvp();loader=make_mvp_loader(source.dataset('train'),epoch=1)
    with pytest.raises(ValueError,match='set_epoch'):
        epoch_mvp(model,loader,device='cpu',epoch=2,optimizer=build_mock_optimizer(model),max_batches=1)


def test_actual_eager_cuda_fp32_nine_class_training_validation_smoke():
    code='''
import json,torch,tempfile
from pathlib import Path
from backend.app.ai.mock_mvp_training import Phase6MockSource,build_mvp,make_mvp_loader,epoch_mvp,checkpoint_metadata,save_checkpoint,load_checkpoint
from backend.app.ai.mock_training_loop import build_mock_optimizer
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
assert torch.cuda.is_available() and '3050' in torch.cuda.get_device_name(0)
source=Phase6MockSource(Path('Data/Mock_Data'));model=build_mvp().to('cuda')
train=epoch_mvp(model,make_mvp_loader(source.dataset('train'),epoch=1),device='cuda',epoch=1,optimizer=build_mock_optimizer(model),max_batches=1)
valid=epoch_mvp(model,make_mvp_loader(source.dataset('validation'),epoch=1),device='cuda',epoch=1)
assert train['optimizer_steps']==1 and train['finite_gradient_parameter_tensors']==92
assert valid['optimizer_steps']==0 and valid['validation_no_grad_verified']
assert all(p.dtype==torch.float32 and p.grad is None for p in model.parameters())
with tempfile.TemporaryDirectory(prefix='mock-mvp-cuda-fixture-') as temp:
 path=Path(temp)/'mock_phase_6'/'fixture'/'best_checkpoint.pt';path.parent.mkdir(parents=True)
 metadata=checkpoint_metadata(1,valid,'best','fixture');metadata['software_fixture']=True
 save_checkpoint(path,model,metadata)
 restored=build_mvp().to('cuda');load_checkpoint(path,restored,kind='best')
 assert all(torch.equal(v,restored.state_dict()[k]) for k,v in model.state_dict().items())
print(json.dumps({'eager_cuda_fp32':True,'nine_classes':True,'test_evaluated':False}))
'''
    process=subprocess.run([str(ROOT/'.venv-gpu/Scripts/python.exe'),'-c',code],cwd=ROOT,
        env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'),capture_output=True,text=True,timeout=240)
    assert process.returncode==0,process.stdout+process.stderr
    assert json.loads(process.stdout.strip().splitlines()[-1])['nine_classes']


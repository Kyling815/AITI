"""Phase9 software fixtures only; post_test_development=true, no canonical TEST inference."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import Mock
import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader
from backend.app.ai.mock_resolution512 import (
    Phase9Source,make_loader,epoch_512,forward_512,bn_snapshot,oom_guard,OOM_MESSAGE,
    checkpoint_metadata,save_checkpoint,load_checkpoint,FLAGS,
)
from backend.app.ai.mock_mvp_training import build_mvp,initialization_control,state_digest
from backend.app.ai.mock_model_baseline import build_mock_baseline
from backend.app.ai.mock_training_loop import MockMaskedLoss,build_mock_optimizer
from backend.app.ai.mock_segmentation_dataset import letterbox_pair
from backend.app.ai.segmentation_dataset import SegmentationPair
from scripts.analyze_mock_resolution512 import mask_geometry,representation_stats,bounded_indices
ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope='module')
def source():return Phase9Source(ROOT/'Data/Mock_Data')


def smoke_loader(source,partition='train',*,good=False,epoch=1):
    dataset=source.dataset(partition);dataset.set_epoch(epoch if partition=='train' else 0)
    index=next(i for i,(sample,_) in enumerate(dataset.records) if (sample.label=='normal')==good)
    return DataLoader(dataset,batch_size=1,sampler=[index],num_workers=0,
        generator=torch.Generator().manual_seed(42+(epoch if partition=='train' else 0)))


def test_geometry_nearest_mask_and_valid_padding_exact():
    image=np.zeros((960,1280,3),np.uint8);mask=np.zeros((960,1280),np.int64);mask[100:121,300:309]=3
    result,valid,geometry=letterbox_pair(SegmentationPair(image,mask,'fixture'),512)
    expected=np.asarray(Image.fromarray(mask.astype(np.uint8)).resize((512,384),Image.Resampling.NEAREST))
    assert geometry['resized_hw']==(384,512) and geometry['padding_ltrb']==(0,64,0,64)
    assert valid.sum()==196608 and np.array_equal(result.mask[64:448],expected)
    assert not valid[:64].any() and not valid[448:].any() and not result.mask[~valid].any()
    assert set(np.unique(result.mask))=={0,3}


def test_source_only_train_validation_and_test_rejection(source):
    assert len(source.records)==210 and len(source.dataset('train'))==172 and len(source.dataset('validation'))==38
    with pytest.raises(ValueError,match='TEST'):source.dataset('test')
    test_id=next(k for k,v in source.split['assignments'].items() if v=='test')
    with pytest.raises(ValueError,match='TEST'):source.check_sample(test_id,'validation')
    assert source.dataset('train').config.model_dump()=={**source.dataset('train').config.model_dump(),'image_size':512}


def test_only_preprocessing_size_differs_from_phase6(source):
    from backend.app.core.mock_segmentation_data import MockPreprocessingConfig
    for partition in ('train','validation'):
        actual=source.dataset(partition).config.model_dump();old=MockPreprocessingConfig(train_augmentation=partition=='train').model_dump()
        assert {k:(old[k],actual[k]) for k in old if old[k]!=actual[k]}=={'image_size':(256,512)}


def test_exact_phase6_initial_state_and_architecture():
    model=build_mvp();baseline=build_mock_baseline()
    proof=initialization_control(model,baseline,[torch.nn.Conv2d(3,4,1)])
    assert proof['parameter_count']==12461017 and proof['head_initialization_unchanged']
    another=build_mvp()
    assert all(torch.equal(value,another.state_dict()[key]) for key,value in model.state_dict().items())
    assert type(model.decoder[4].layers[5]) is torch.nn.Identity and model.head.out_channels==9


@pytest.mark.parametrize('good',[True,False])
def test_loss_is_exact_old_ce_dice_and_valid_pixels(good):
    torch.manual_seed(42);z=torch.randn(1,9,512,512,requires_grad=True)
    y=torch.zeros(1,512,512,dtype=torch.long);v=torch.ones_like(y,dtype=torch.bool);v[:,:64]=False;v[:,448:]=False
    if not good:y[:,90:94,180]=1
    parts=MockMaskedLoss().components(z,y,v)
    expected=torch.nn.functional.cross_entropy(z.permute(0,2,3,1)[v],y[v])
    assert torch.equal(parts['cross_entropy'],expected)
    assert torch.equal(parts['total'],.5*expected+.5*parts['foreground_dice_loss'])
    if good:assert parts['foreground_dice_loss']==0 and parts['foreground_dice_loss'].requires_grad
    changed=z.detach().clone();changed[:,:,:64]=999;changed.requires_grad_()
    assert torch.equal(MockMaskedLoss()(z,y,v),MockMaskedLoss()(changed,y,v))
    parts['total'].backward();assert torch.count_nonzero(z.grad[:,:,:64])==0


def test_cpu_actual_ng_train_and_deterministic_512_validation(source):
    model=build_mvp();optimizer=build_mock_optimizer(model);before=state_digest(model)
    assert [g['lr'] for g in optimizer.param_groups]==[3e-5,3e-4]
    result=epoch_512(model,smoke_loader(source),device='cpu',epoch=1,optimizer=optimizer,max_batches=1)
    assert result['input_shape']==[1,3,512,512] and result['logits_shape']==[1,9,512,512]
    assert result['optimizer_steps']==1 and result['finite_gradient_parameter_tensors']==92
    assert before!=state_digest(model)
    before=state_digest(model)
    a=epoch_512(model,smoke_loader(source,'validation'),device='cpu',epoch=1,max_batches=1)
    b=epoch_512(model,smoke_loader(source,'validation'),device='cpu',epoch=1,max_batches=1)
    assert a==b and state_digest(model)==before and a['normalization_count']==1
    assert a['metrics']['valid_pixels']==196608 and a['validation_no_grad_verified']


@pytest.mark.parametrize('fault',['nan_loss','inf_logits','nan_grad','bad_gt','empty_valid','normalization','test_id','bn','source','balanced_loss'])
def test_fail_before_update(source,monkeypatch,fault):
    model=build_mvp();loader=smoke_loader(source);opt=build_mock_optimizer(model);step=Mock();monkeypatch.setattr(opt,'step',step)
    criterion=MockMaskedLoss();handle=None
    if fault=='nan_loss':
        original=criterion.components
        def changed(*a):
            row=original(*a);row['total']=row['total']*float('nan');return row
        monkeypatch.setattr(criterion,'components',changed)
    elif fault=='inf_logits':handle=model.head.register_forward_hook(lambda m,a,out:out*float('inf'))
    elif fault=='nan_grad':handle=model.head.weight.register_hook(lambda g:g*float('nan'))
    elif fault=='normalization':handle=model.encoder.conv1.register_forward_pre_hook(lambda m,a:((a[0]-model.rgb_mean)/model.rgb_std,))
    elif fault=='bn':
        def mutate(*a):
            with torch.no_grad():model.encoder.bn1.running_mean.add_(1)
        handle=model.head.register_forward_hook(mutate)
    elif fault in ('bad_gt','empty_valid','test_id'):
        original=type(loader.dataset).__getitem__
        def changed(self,index):
            row=original(self,index)
            if fault=='bad_gt':row['mask'][80,90]=99
            elif fault=='empty_valid':row['valid_pixels'][:]=False
            else:row['sample_id']=next(k for k,v in source.split['assignments'].items() if v=='test')
            return row
        monkeypatch.setattr(type(loader.dataset),'__getitem__',changed)
    elif fault=='source':monkeypatch.setattr(source,'check_sample',Mock(side_effect=ValueError('Source changed')))
    else:
        from backend.app.ai.mock_balanced_ce import BalancedCELoss
        criterion=BalancedCELoss()
    try:
        with pytest.raises(ValueError):epoch_512(model,loader,device='cpu',epoch=1,optimizer=opt,criterion=criterion,max_batches=1)
        step.assert_not_called()
    finally:
        if handle:handle.remove()


def test_oom_fail_closed_one_invocation_no_fallback():
    action=Mock(side_effect=torch.cuda.OutOfMemoryError('simulated512 OOM'));blocked=Mock()
    with pytest.raises(torch.cuda.OutOfMemoryError):oom_guard(action,blocked)
    action.assert_called_once();blocked.assert_called_once()
    assert blocked.call_args.args[0]['status']==OOM_MESSAGE and blocked.call_args.args[0]['automatic_retries']==0


def test_geometry_and_representation_formulas():
    mask=np.zeros((20,20),bool);mask[5:8,5:9]=True;mask[15,15]=True
    shape=mask_geometry(mask);assert shape['connected_components']==2 and shape['foreground_pixels']==13
    assert sum(c['area'] for c in shape['components'])==13
    target=np.zeros((512,512),np.int64);target[100:103,200]=1;valid=np.ones_like(target,bool)
    features=np.zeros((16,512,512),np.float32);features[:,target==1]=2
    result=representation_stats(features,np.zeros((9,512,512),np.float32),target,valid,1)
    row=result['comparisons']['gt_foreground_vs_general_background']
    assert row['centroid_distance']==8 and row['centroid_cosine_similarity'] is None
    assert result['groups']['gt_foreground']['mean_channel_population_variance']==0
    assert len(bounded_indices(valid))==4096


def test_scoped512_checkpoint_no_old_warmstart(tmp_path):
    model=build_mvp();path=tmp_path/'mock_phase_9'/'fixture'/'best_checkpoint.pt';path.parent.mkdir(parents=True)
    v=dict(partition='validation',epoch=1,samples=38,optimizer_steps=0,software_smoke_only=False,
        metrics=dict(macro_foreground_dice=.1,macro_foreground_f1=.1),losses=dict(total=1.),**FLAGS)
    meta=checkpoint_metadata(1,v,'best','fixture');save_checkpoint(path,model,meta)
    restored=build_mvp();assert load_checkpoint(path,restored,kind='best')['input_size']==512
    assert all(torch.equal(value,restored.state_dict()[key]) for key,value in model.state_dict().items())
    with pytest.raises(ValueError):load_checkpoint(tmp_path/'mock_phase_6/fixture/best_checkpoint.pt',model,kind='best')
    bad=deepcopy(meta);bad['input_size']=256
    with pytest.raises(ValueError):save_checkpoint(path,model,bad)


def test_actual_eager_cuda_fp32_ng_and_good_capacity():
    code='''
import json,torch,gc
from pathlib import Path
from torch.utils.data import DataLoader
from backend.app.ai.mock_resolution512 import Phase9Source,epoch_512
from backend.app.ai.mock_mvp_training import build_mvp
from backend.app.ai.mock_training_loop import build_mock_optimizer
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
assert torch.cuda.is_available() and '3050' in torch.cuda.get_device_name(0)
source=Phase9Source(Path('Data/Mock_Data'));model=build_mvp().to('cuda');opt=build_mock_optimizer(model)
torch.cuda.reset_peak_memory_stats()
for good in (False,True):
 dataset=source.dataset('train');dataset.set_epoch(1)
 idx=next(i for i,(sample,_) in enumerate(dataset.records) if (sample.label=='normal')==good)
 loader=DataLoader(dataset,batch_size=1,sampler=[idx],num_workers=0,generator=torch.Generator().manual_seed(43))
 result=epoch_512(model,loader,device='cuda',epoch=1,optimizer=opt,max_batches=1)
 assert result['optimizer_steps']==1 and result['finite_gradient_parameter_tensors']==92
 assert result['input_shape']==[1,3,512,512] and result['logits_shape']==[1,9,512,512]
stats={'post_test_development':True,'eager_cuda':True,'fp32':True,'batch_size':1,'input_size':512,
 'allocated_bytes':torch.cuda.memory_allocated(),'reserved_bytes':torch.cuda.memory_reserved(),
 'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
del model,opt;gc.collect();torch.cuda.empty_cache();stats['allocated_after_cleanup']=torch.cuda.memory_allocated()
print(json.dumps(stats))
'''
    process=subprocess.run([str(ROOT/'.venv-gpu/Scripts/python.exe'),'-c',code],cwd=ROOT,
        env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'),capture_output=True,text=True,timeout=240)
    if process.returncode and ('out of memory' in process.stderr.lower() or 'outofmemory' in process.stderr.lower()):
        pytest.fail(OOM_MESSAGE+'; no alternate precision/resolution permitted')
    assert process.returncode==0,process.stdout+process.stderr
    result=json.loads(process.stdout.strip().splitlines()[-1]);assert result['eager_cuda'] and result['fp32']

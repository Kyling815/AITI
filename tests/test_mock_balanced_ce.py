"""Phase8 software-only tests; post_test_development=true, no canonical TEST inference."""
from copy import deepcopy
import json
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from backend.app.ai.mock_balanced_ce import (
    BalancedCELoss, FLAGS, checkpoint_metadata, save_checkpoint, load_checkpoint,
)
from backend.app.ai.mock_training_loop import MockMaskedLoss
from backend.app.ai.mock_mvp_training import build_mvp, build_mock_baseline, initialization_control, CLASSES
from scripts import run_mock_balanced_ce as runner
from scripts.mock_balanced_artifacts import comparison, write_visualizations, write_class_csv


def values(good=False):
    torch.manual_seed(42)
    logits=torch.randn(1,9,3,4,requires_grad=True)
    target=torch.tensor([[[0,0,0,0],[0,1,3,0],[0,0,0,0]]],dtype=torch.long)
    if good:target.zero_()
    valid=torch.ones_like(target,dtype=torch.bool);valid[:,0]=False
    return logits,target,valid


def test_exact_ng_balanced_formula_unweighted_not_pixel_mean():
    logits,target,valid=values()
    result=BalancedCELoss().components(logits,target,valid)
    per=F.cross_entropy(logits,target,reduction='none')
    fg=per[valid&(target>0)].mean();bg=per[valid&(target==0)].mean()
    expected=.5*fg+.5*bg
    assert torch.equal(result['ce_balanced'],expected)
    assert torch.equal(result['ce_foreground'],fg) and torch.equal(result['ce_background'],bg)
    assert not torch.equal(result['ce_balanced'],per[valid].mean())
    assert torch.equal(result['total'],.5*expected+.5*result['foreground_dice_loss'])


def test_good_fallback_full_background_ce_and_graph_zero():
    logits,target,valid=values(good=True)
    row=BalancedCELoss().components(logits,target,valid)
    expected=F.cross_entropy(logits.permute(0,2,3,1)[valid],target[valid])
    assert torch.allclose(row['ce_balanced'],expected)
    assert row['ce_foreground'] is None and row['active_foreground_classes']==0
    assert row['foreground_dice_loss']==0 and row['foreground_dice_loss'].requires_grad
    assert torch.allclose(row['total'],.5*expected) # OUTER .5, no additional Good .5.
    row['total'].backward();assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize('good',[True,False])
def test_dice_bitwise_unchanged_and_padding_no_gradient(good):
    logits,target,valid=values(good)
    row=BalancedCELoss().components(logits,target,valid)
    old=MockMaskedLoss().components(logits,target,valid)
    assert torch.equal(row['foreground_dice_loss'],old['foreground_dice_loss'])
    changed=logits.detach().clone();changed[:,:,0]=999;changed.requires_grad_()
    repeated=BalancedCELoss().components(changed,target,valid)
    for key in ('total','ce_balanced','ce_background','foreground_dice_loss'):
        assert torch.equal(row[key],repeated[key])
    row['total'].backward();assert torch.count_nonzero(logits.grad[:,:,0])==0


@pytest.mark.parametrize('fault',['empty_valid','no_background','bad_id','float_target','float_valid','nan','inf','batch2','weights'])
def test_invalid_domain_rejected_without_division_by_zero(fault):
    logits,target,valid=values();loss=BalancedCELoss()
    if fault=='empty_valid':valid[:]=False
    elif fault=='no_background':target[:]=1
    elif fault=='bad_id':target[:,1,0]=9
    elif fault=='float_target':target=target.float()
    elif fault=='float_valid':valid=valid.float()
    elif fault=='nan':logits=logits*float('nan')
    elif fault=='inf':logits=logits*float('inf')
    elif fault=='batch2':logits=logits.repeat(2,1,1,1);target=target.repeat(2,1,1);valid=valid.repeat(2,1,1)
    else:loss.original=MockMaskedLoss([1.]*9)
    with pytest.raises(ValueError):loss.components(logits,target,valid)


def test_deterministic_values_and_gradients():
    logits,target,valid=values();other=logits.detach().clone().requires_grad_()
    a=BalancedCELoss()(logits,target,valid);b=BalancedCELoss()(other,target,valid)
    a.backward();b.backward()
    assert torch.equal(a,b) and torch.equal(logits.grad,other.grad)


def test_original_architecture_exact_initial_state_count_and_independence():
    model,baseline=build_mvp(),build_mock_baseline()
    control=initialization_control(model,baseline,[torch.nn.Conv2d(3,3,1)])
    assert control['parameter_count']==12461017 and control['independent_baseline_and_anomaly_storage']
    assert isinstance(model.decoder[4].layers[5],torch.nn.Identity)
    assert model.head.out_channels==9


def valid_summary():
    return dict(partition='validation',optimizer_steps=0,epoch=1,samples=38,software_smoke_only=False,
        metrics=dict(macro_foreground_dice=.4,macro_foreground_f1=.4),losses=dict(total=1.),**FLAGS)


def test_scoped_checkpoint_roundtrip_post_test_flags(tmp_path):
    path=tmp_path/'mock_phase_8'/'fixture'/'best_checkpoint.pt';path.parent.mkdir(parents=True)
    model=build_mvp();meta=checkpoint_metadata(1,valid_summary(),'best','fixture')
    save_checkpoint(path,model,meta);restored=build_mvp()
    assert load_checkpoint(path,restored,kind='best')==meta
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in model.state_dict().items())
    bad=deepcopy(meta);bad['post_test_development']=False
    with pytest.raises(ValueError):save_checkpoint(path,model,bad)
    with pytest.raises(ValueError):load_checkpoint(tmp_path/'mock_phase_6'/'fixture'/'best_checkpoint.pt',model,kind='best')
    final=path.with_name('final_checkpoint.pt');fm=checkpoint_metadata(1,valid_summary(),'final','fixture')
    save_checkpoint(final,model,fm)
    with pytest.raises(FileExistsError):save_checkpoint(final,model,fm)


@pytest.mark.parametrize('version',['','../escape','fixture','20261020_balanced_ce_v2','C:\\outside'])
def test_run_cannot_escape_or_search_versions(tmp_path,monkeypatch,version):
    monkeypatch.setattr(runner,'DEV_ROOT',tmp_path/'mock_phase_8')
    with pytest.raises(ValueError):runner.new_directory(version)


def test_run_never_overwrites_existing(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'DEV_ROOT',tmp_path/'mock_phase_8')
    runner.new_directory('20261020_balanced_ce_v1')
    with pytest.raises(FileExistsError):runner.new_directory('20261020_balanced_ce_v1')


def test_artifacts_all_explicit_post_test_status(tmp_path):
    from PIL import Image
    target=np.zeros((256,256),np.uint8);target[120,120]=1
    items=[dict(sample_id='fixture_ng',target=target,valid=np.ones_like(target,bool),prediction=np.zeros_like(target),
        is_good=False,image=np.zeros((256,256,3),np.float32),probabilities=np.full((9,256,256),1/9,np.float32))]
    rows=write_visualizations(tmp_path,items)
    assert rows['post_test_development']
    for path in tmp_path.rglob('*.png'):
        with Image.open(path) as image:assert image.info['post_test_development']=='true'
    with np.load(tmp_path/'visualizations/fixture_ng/probabilities.npz',allow_pickle=False) as data:
        assert bool(data['post_test_development'])
    with (tmp_path/'visualizations/fixture_ng/example.json').open() as stream:assert json.load(stream)['post_test_development']

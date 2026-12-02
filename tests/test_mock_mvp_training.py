"""Phase6 software fixtures, not a model-quality experiment or TEST evaluation."""
from copy import deepcopy
import json
import numpy as np
import pytest
import torch
from torch import nn
from backend.app.ai.mock_mvp_training import (
    CLASSES,ARCHITECTURE,Phase6MockSource,build_mvp,assert_mvp,augment_metrics,good_statistics,
    checkpoint_rank,is_better,checkpoint_metadata,save_checkpoint,load_checkpoint,initialization_control,
)
from backend.app.ai.mock_training_loop import MockMaskedLoss,MockMaskedMetrics
from backend.app.ai.mock_model_baseline import build_mock_baseline
from scripts import run_mock_mvp_training as runner
from scripts.mock_mvp_artifacts import choose_examples


def validation(dice=.4,f1=.4,loss=1.,epoch=1):
    return {'partition':'validation','optimizer_steps':0,'samples':38,'epoch':epoch,'software_smoke_only':False,
        'metrics':{'macro_foreground_dice':dice,'macro_foreground_f1':f1},'losses':{'total':loss}}


def test_selection_lexicographic_exact_ties_keep_first():
    original=validation()
    assert is_better(validation(.5,.1,10),original)
    assert is_better(validation(.4,.5,10),original)
    assert is_better(validation(.4,.4,.9),original)
    assert not is_better(deepcopy(original),original)
    assert not is_better(validation(.3,.99,.01),original)


@pytest.mark.parametrize('partition',['test','train','TEST','unknown'])
def test_selection_never_test_or_train_even_first_checkpoint(partition):
    value=validation();value['partition']=partition
    with pytest.raises(ValueError):is_better(value,None)


@pytest.mark.parametrize('number',[float('nan'),float('inf'),None])
def test_selection_nonfinite_rejected(number):
    with pytest.raises(ValueError):checkpoint_rank(validation(dice=number))


def test_phase4_loss_padding_and_good_connected_zero_unchanged():
    torch.manual_seed(7)
    logits=torch.randn(1,9,3,4,requires_grad=True);target=torch.zeros(1,3,4,dtype=torch.long)
    valid=torch.ones_like(target,dtype=torch.bool);valid[:,0]=False;target[:,1,1]=3
    criterion=MockMaskedLoss()
    before=criterion.components(logits,target,valid)
    changed=logits.detach().clone();changed[:,:,0]=1000;changed.requires_grad_()
    after=criterion.components(changed,target,valid)
    assert all(torch.equal(before[k],after[k]) for k in ('total','cross_entropy','foreground_dice_loss'))
    assert before['active_foreground_classes']==1
    before['total'].backward()
    assert torch.count_nonzero(logits.grad[:,:,0])==0
    good=criterion.components(logits.detach().requires_grad_(),torch.zeros_like(target),valid)
    assert good['foreground_dice_loss']==0 and good['foreground_dice_loss'].requires_grad
    assert torch.equal(good['total'],.5*good['cross_entropy']+.5*good['foreground_dice_loss'])


def test_multiclass_micro_not_binary_and_collapse_not_pixel_accuracy():
    target=torch.tensor([[[1,2],[0,0]]]);pred=torch.tensor([[[2,2],[1,0]]])
    logits=torch.full((1,9,2,2),-10.)
    logits.scatter_(1,pred[:,None],10.)
    metrics=MockMaskedMetrics();metrics.update(logits,target,torch.ones_like(target,dtype=torch.bool))
    result=augment_metrics(metrics.compute())
    assert result['micro_foreground_dice']==pytest.approx(.4)
    assert result['micro_foreground_iou']==pytest.approx(.25)
    assert result['collapse']['flags']==['PARTIAL_CLASS_COLLAPSE']
    assert result['collapse']['gt_present_classes_recall_gt0']==1
    assert result['per_class']['foreign_fiber']['dice'] is None


@pytest.mark.parametrize('predicted,flag',[(0,'ALL_BACKGROUND_COLLAPSE'),(1,'SINGLE_CLASS_COLLAPSE')])
def test_exact_coverage_collapse_flags(predicted,flag):
    target=torch.tensor([[[1,2],[0,0]]]);logits=torch.zeros(1,9,2,2);logits[:,predicted]=2.
    m=MockMaskedMetrics();m.update(logits,target,torch.ones_like(target,dtype=torch.bool))
    assert augment_metrics(m.compute())['collapse']['flags']==[flag]


def test_good_diagnostics_no_fabricated_acceptance_threshold():
    rows=[{'predicted_foreground_fraction':x} for x in (0.,.01,.1)]
    result=good_statistics(rows)
    assert result['mean']==pytest.approx(.11/3) and result['maximum']==.1
    assert result['production_false_alarm_threshold'] is None
    assert good_statistics([])['mean'] is None


@pytest.mark.parametrize('fault',['earlier_relu','final_relu','fp16','wrong_head'])
def test_isolated_model_contract_rejects_other_architecture_changes(fault):
    model=build_mvp()
    if fault=='earlier_relu':model.decoder[0].layers[2]=nn.Identity()
    elif fault=='final_relu':model.decoder[4].layers[5]=nn.ReLU()
    elif fault=='fp16':model.half()
    else:model.head=nn.Conv2d(16,2,1)
    with pytest.raises(ValueError):assert_mvp(model)


def test_model_initial_state_parameter_count_and_no_storage_sharing():
    model,baseline=build_mvp(),build_mock_baseline()
    independent=nn.Conv2d(3,4,1)
    proof=initialization_control(model,baseline,[independent])
    assert proof['parameter_count']==12461017 and proof['head_initialization_unchanged']
    model.encoder.conv1.weight=baseline.encoder.conv1.weight
    with pytest.raises(ValueError,match='storage'):initialization_control(model,baseline,[independent])


def test_checkpoint_research_flags_roundtrip_and_no_production_destination(tmp_path):
    model=build_mvp();path=tmp_path/'mock_phase_6'/'fixture'/'best_checkpoint.pt';path.parent.mkdir(parents=True)
    with torch.no_grad():model.head.bias.add_(.1)  # Temporary fixture tests actual state restore, not real initialization.
    meta=checkpoint_metadata(1,validation(),'best','fixture');meta['software_fixture']=True
    save_checkpoint(path,model,meta)
    restored=build_mvp();result=load_checkpoint(path,restored,kind='best')
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in model.state_dict().items())
    assert result['mock_only'] and not result['production_eligible'] and not result['registered'] and not result['wanek_validated']
    assert result['architecture_version']==ARCHITECTURE and result['final_activation']=='Identity'
    with pytest.raises(ValueError):save_checkpoint(tmp_path/'best_checkpoint.pt',model,meta)
    with pytest.raises(ValueError):load_checkpoint(path,build_mvp(),kind='final')
    # Only rolling BEST may replace a file owned by this research run.
    final=path.with_name('final_checkpoint.pt');fm=checkpoint_metadata(1,validation(),'final','fixture')
    save_checkpoint(final,model,fm)
    with pytest.raises(FileExistsError):save_checkpoint(final,model,fm)
    bad=deepcopy(meta);bad['production_eligible']=True
    with pytest.raises(ValueError,match='MOCK-only'):save_checkpoint(path,model,bad)


@pytest.mark.parametrize('version',['../escape','','.','sub/path','C:\\outside'])
def test_new_exclusive_directory_rejects_escape(tmp_path,monkeypatch,version):
    monkeypatch.setattr(runner,'DEV_ROOT',tmp_path/'mock_phase_6')
    with pytest.raises(ValueError):runner.new_directory(version)


def test_directory_does_not_overwrite(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'DEV_ROOT',tmp_path/'mock_phase_6')
    runner.new_directory('fixture')
    with pytest.raises(FileExistsError):runner.new_directory('fixture')


def test_visual_selection_canonical_not_success_or_worst_ranking():
    items=[]
    for sid,label,bad in [('z',1,False),('b',1,True),('a',0,True),('c',2,False)]:
        target=np.zeros((2,2),np.uint8);target[0,0]=label
        pred=target.copy()
        if bad:pred[1,1]=8
        items.append({'sample_id':sid,'target':target,'valid':np.ones((2,2),bool),'prediction':pred,'is_good':label==0})
    result=choose_examples(items)
    assert [x['sample_id'] for x,roles in result]==['a','b','c']
    assert 'first_class_1' in next(roles for x,roles in result if x['sample_id']=='b')
    assert 'canonical_failure' in next(roles for x,roles in result if x['sample_id']=='a')


def test_scientific_artifacts_csv_and_fixed_scale_maps(tmp_path):
    from scripts.mock_mvp_artifacts import write_visualizations,write_curves,write_confusion,write_class_csv
    import csv
    items=[]
    for sid,label in [('fixture_good',0),('fixture_ng',1)]:
        target=np.zeros((256,256),np.uint8);target[100,100]=label
        probabilities=np.full((9,256,256),1/9,dtype=np.float32)
        items.append({'sample_id':sid,'target':target,'prediction':np.zeros_like(target),
            'valid':np.ones_like(target,dtype=bool),'image':np.zeros((256,256,3),np.float32),
            'is_good':label==0,'probabilities':probabilities})
    examples=write_visualizations(tmp_path,items)
    assert len(examples['examples'])==2
    assert (tmp_path/'visualizations/fixture_ng/class_probability_1.png').is_file()
    logits=torch.zeros(1,9,2,2);target=torch.tensor([[[1,2],[0,0]]])
    metrics=MockMaskedMetrics();metrics.update(logits,target,torch.ones_like(target,dtype=torch.bool))
    value={'epoch':1,'metrics':augment_metrics(metrics.compute()),'losses':{'total':1.}}
    write_curves(tmp_path/'curves.png',[{'epoch':1,'train':value,'validation':value}])
    write_confusion(tmp_path/'confusion.png',value)
    write_class_csv(tmp_path/'metrics.csv',value,value)
    with (tmp_path/'metrics.csv').open(newline='',encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
    assert len(rows)==18 and set(x['checkpoint'] for x in rows)=={'best','final'}


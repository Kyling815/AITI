"""Phase5G control, guard, classification and exclusive-artifact fixtures."""
import inspect
from pathlib import Path
import pytest
import torch
from torch import nn

from backend.app.ai.mock_binary_diagnostic import assert_binary_model, BinaryCriteria, advance_binary_gate
from backend.app.ai.mock_binary_dice_retry import train_dice_heavy_epoch
from backend.app.ai.mock_final_relu_ablation import (
    build_identity_baseline, assert_identity_model, train_identity_epoch, classify_ablation,
    PASSED,REMOVED,PERSISTED,HURT,INCONCLUSIVE,
)
from scripts import run_mock_final_relu_ablation as runner


@pytest.fixture(autouse=True)
def threads():
    before=torch.get_num_threads(); torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def test_seed_rng_and_exact_final_only_architecture():
    rng=torch.random.get_rng_state().clone()
    model=build_identity_baseline()
    assert torch.equal(rng,torch.random.get_rng_state())
    assert type(model.decoder[4].layers[5]) is nn.Identity
    assert sum(type(m) is nn.ReLU for b in model.decoder for m in b.layers)==9
    assert sum(p.numel() for p in model.parameters())==12460898
    assert_identity_model(model)
    with pytest.raises(ValueError): assert_binary_model(model)
    with pytest.raises(ValueError): build_identity_baseline(seed=43)


@pytest.mark.parametrize('poison',['earlier_activation','final_activation','bn_policy','fp16'])
def test_second_architecture_or_precision_change_rejected(poison):
    model=build_identity_baseline()
    if poison=='earlier_activation': model.decoder[0].layers[5]=nn.Identity()
    if poison=='final_activation': model.decoder[4].layers[5]=nn.LeakyReLU()
    if poison=='bn_policy': model.freeze_encoder_batchnorm=False
    if poison=='fp16': model.half()
    with pytest.raises(ValueError): assert_identity_model(model)


def test_training_loop_is_exact_phase5e_except_isolated_guard_and_forward():
    old=inspect.getsource(train_dice_heavy_epoch).strip()
    new=inspect.getsource(train_identity_epoch).strip().replace('train_identity_epoch','train_dice_heavy_epoch').replace('assert_identity_model','assert_binary_model').replace('forward_identity','forward_binary')
    assert new==old


def test_forward_and_optimizer_keep_original_normalization_and_groups():
    from backend.app.ai.mock_binary_diagnostic import forward_binary,build_binary_optimizer
    from backend.app.ai.mock_final_relu_ablation import forward_identity,build_identity_optimizer
    for new,old in ((forward_identity,forward_binary),(build_identity_optimizer,build_binary_optimizer)):
        current=inspect.getsource(new).strip().replace('forward_identity','forward_binary').replace('build_identity_optimizer','build_binary_optimizer').replace('assert_identity_model','assert_binary_model')
        assert current==inspect.getsource(old).strip()


def fixture_final():
    return {'metrics':{'foreground_dice':0.,'foreground_iou':0.},
        'per_image':[{'is_good':True,'predicted_foreground_fraction':0.}]}


def fixture_diagnostics():
    return [{'is_good':True}]+[{'is_good':False,'non_mutating_verified':True,
        'head_input_features':{'gt_foreground':{'zero_feature_vector_fraction':0.,'l2_norm':1.}},
        'gradients':{'identity_gradient_exactly_equal':True,'groupnorm_output':{'gt_foreground':{'l2_norm':1.}}}} for _ in range(3)]


@pytest.mark.parametrize('case,expected',[('passed',PASSED),('removed',REMOVED),('zeros',PERSISTED),
    ('blocked_gradient',PERSISTED),('hurt',HURT),('failure',INCONCLUSIVE),('incomplete',INCONCLUSIVE)])
def test_predeclared_single_classification(case,expected):
    final,diag=fixture_final(),fixture_diagnostics()
    if case=='zeros': diag[1]['head_input_features']['gt_foreground']['zero_feature_vector_fraction']=.5
    if case=='blocked_gradient': diag[1]['gradients']['groupnorm_output']['gt_foreground']['l2_norm']=0
    if case=='hurt': final['per_image'][0]['predicted_foreground_fraction']=.003
    if case=='incomplete': diag.pop()
    result=classify_ablation(final,diag,succeeded=case=='passed',
        baseline_metrics={'foreground_dice':0.,'foreground_iou':0.},failure='fixture' if case=='failure' else None)
    assert result==expected


def test_original_gate_three_epochs_and_no_epoch_zero_reward():
    assert vars(BinaryCriteria())=={'max_epochs':100,'foreground_dice':.9,'foreground_iou':.8,
        'each_ng_dice':.85,'maximum_good_foreground_fraction':.002,'consecutive_epochs':3}
    assert advance_binary_gate(0,{'all_met':True},epoch=0)==(0,False)
    assert advance_binary_gate(2,{'all_met':True},epoch=3)==(3,True)
    assert advance_binary_gate(2,{'all_met':False},epoch=3)==(0,False)


@pytest.mark.parametrize('version',['../escape','.','','C:\\outside','sub/path'])
def test_output_path_scope(tmp_path,monkeypatch,version):
    monkeypatch.setattr(runner,'DEV_ROOT',tmp_path/'new')
    with pytest.raises(ValueError): runner.new_directory(version)


def test_output_directory_is_exclusive(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'DEV_ROOT',tmp_path/'new')
    path=runner.new_directory('fixture_v1')
    runner.json_new(path/'config.json',{'diagnostic_only':True})
    with pytest.raises(FileExistsError): runner.new_directory('fixture_v1')
    with pytest.raises(FileExistsError): runner.json_new(path/'config.json',{})


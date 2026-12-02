"""Phase5H statistical/geometry/fidelity fixtures; no training experiments."""
from copy import deepcopy
import numpy as np
import pytest
import torch
from torch import nn
from backend.app.ai.mock_foreign_failure_diagnostics import (
    PROTOCOL, STANDARD_EPOCHS, DESCRIPTIVE_EPOCHS, require_fidelity, partitions,
    feature_summary, region_observations, stage_observation, gradient_attribution,
    thinning, mask_geometry, resize_audit, spatial_geometry,
)
from backend.app.ai.mock_decoder_head_diagnostics import ReplayMismatch,state_digest,compare_tree
from scripts import run_mock_foreign_failure_diagnostics as runner


def fidelity():
    return dict(status='PASS',epochs_verified=101,all_epoch_summaries=True,sampler_order=True,
                epoch0=True,six_snapshots=True,final_confusion_and_per_image=True,raw_logits_and_statistics=True)


@pytest.mark.parametrize('broken',[None,{},dict(status='PASS',epochs_verified=100),dict(status='FAIL',epochs_verified=101)])
def test_fidelity_fail_closed(broken):
    with pytest.raises(ReplayMismatch,match='DIAGNOSTIC INVALID'):require_fidelity(broken)


@pytest.mark.parametrize('key',['all_epoch_summaries','sampler_order','epoch0','six_snapshots','final_confusion_and_per_image','raw_logits_and_statistics'])
def test_every_required_fidelity_dimension_mandatory(key):
    proof=fidelity();proof[key]=False
    with pytest.raises(ReplayMismatch):require_fidelity(proof)


def test_protocol_prespecified_tolerance_and_no_epoch86_selection():
    require_fidelity(fidelity())
    assert PROTOCOL['replay_float_atol']==1e-6 and PROTOCOL['replay_float_rtol']==1e-5
    assert STANDARD_EPOCHS==(0,10,25,50,75,100) and set(DESCRIPTIVE_EPOCHS)=={0,10,25,50,75,86,100}
    assert PROTOCOL['no_second_intervention'] and not PROTOCOL['phase6_started']
    compare_tree({'a':1e-3+1e-7,'count':2},{'a':1e-3,'count':2})
    with pytest.raises(ReplayMismatch):compare_tree({'count':2.},{'count':2})


def region_fixture():
    h=-torch.ones(1,16,4,4)
    h[0,0,1,1]=2;h[0,0,2,2]=2;h[:,:,0]=1000
    head=nn.Conv2d(16,2,1)
    with torch.no_grad():
        head.weight.zero_();head.bias.zero_();head.weight[1,0,0,0]=1
    valid=torch.ones(4,4,dtype=torch.bool);valid[0]=False
    target=torch.zeros_like(valid);target[1,1:3]=True
    return h,head,target,valid


def test_four_disjoint_regions_padding_excluded():
    h,head,target,valid=region_fixture()
    groups=partitions(target,head(h).argmax(1)[0].bool(),valid)
    assert [int(x.sum()) for x in groups.values()]==[1,1,1,9]
    assert torch.equal(sum(x.int() for x in groups.values()),valid.int())
    with pytest.raises(ValueError):partitions(target.long(),target,valid)


def test_raw_feature_and_signed_head_decomposition():
    h,head,target,valid=region_fixture()
    result=region_observations(head(h),h,target,valid,head)
    assert result['groups']['TP']['raw_margin']['mean']==2
    assert result['groups']['FN']['raw_margin']['mean']==-1
    assert result['groups']['FN']['features']['channel_mean'][0]==-1
    assert len(result['groups']['FN']['features']['channel_variance'])==16
    assert result['groups']['FN']['head_decomposition']['background_pushing_channels_negative_mean']==[0]
    assert result['groups']['TP']['head_decomposition']['helping_channels_positive_mean']==[0]
    assert result['nearest_observed_feature_distances']['FN_to_TN']['max']==0
    assert result['nearest_observed_feature_distances']['FN_to_TN']['exact_matching_vector_query_count']==1
    assert result['head_algebra_max_abs_error']==0


def test_empty_features_null_not_artificial_perfect():
    r=feature_summary(torch.ones(16,4,4),torch.zeros(4,4,dtype=torch.bool))
    assert r['pixel_count']==0 and r['feature_l2'] is None and r['channel_mean'] is None
    h,head,target,valid=region_fixture();target[:]=False
    result=region_observations(head(h),h,target,valid,head)
    assert result['groups']['FN']['head_decomposition'] is None


def test_conservative_multiscale_mixed_cells_not_independent_centroids():
    h,head,target,valid=region_fixture()
    masks=partitions(target,head(h).argmax(1)[0].bool(),valid)
    stage=stage_observation(torch.ones(1,3,1,1),masks)
    assert stage['cells_intersecting_gt']==stage['mixed_tp_fn_cells']==1
    assert stage['fn_only_cells']==0 and stage['centroid_distances']['TP_vs_FN']==0
    assert stage['centroid_distances']['FN_vs_pure_non_GT'] is None
    assert stage['coverage_gt_cell_units']==pytest.approx(2/16)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Module();self.encoder.layer4=nn.Sequential(nn.Identity(),nn.Conv2d(16,16,1,bias=False))
        self.decoder=nn.ModuleList([nn.Identity(),nn.Identity(),nn.Identity(),nn.Conv2d(16,16,1,bias=False),nn.Conv2d(16,16,1,bias=False)])
        self.head=nn.Conv2d(16,2,1)
        with torch.no_grad():
            for module in (self.encoder.layer4[1],self.decoder[3],self.decoder[4]):
                module.weight.zero_()
                for i in range(16):module.weight[i,i,0,0]=1
            self.head.weight.zero_();self.head.bias.zero_();self.head.weight[1,0,0,0]=1


def test_exact_region_gradient_partition_no_mutation_or_extra_update():
    model=Toy();h,head,target,valid=region_fixture()
    feature=model.decoder[4](model.decoder[3](model.encoder.layer4(h)))
    logits=model.head(feature)
    model.head.bias.grad=torch.tensor([3.,-3.])
    state,grad=state_digest(model),state_digest(model,gradients=True)
    result=gradient_attribution(model,logits,feature,target,valid)
    assert result['gradient_partition_verified'] and result['optimizer_updates']==0
    assert max(result['partition_sum_max_abs_errors'].values())<1e-6
    assert result['regions']['FN']['negative_margin_derivative_fraction']==1
    assert result['regions']['TN']['negative_margin_derivative_fraction']==0
    assert result['regions']['FN']['prehead_identity']['rms_norm']>0
    assert state_digest(model)==state and state_digest(model,gradients=True)==grad


def test_skeleton_line_and_local_thickness_pixel_center_convention():
    mask=np.zeros((9,9),bool);mask[4,2:7]=True
    geometry,aux=mask_geometry(mask)
    assert np.array_equal(thinning(mask),mask)
    assert geometry['skeleton_pixels']==5 and geometry['skeleton_endpoint_count']==2
    assert geometry['approximate_skeleton_graph_length_pixels']==4
    assert geometry['approximate_thickness_2edt']['mean']==2
    assert geometry['raster_width_proxy_2edt_minus1']['mean']==1


def test_resize_loss_component_accounting_no_source_edit():
    from PIL import Image
    mask=np.zeros((512,512),bool);mask[0,0]=True;mask[100:108,100:108]=True
    before=mask.copy();small=np.asarray(Image.fromarray(mask.astype(np.uint8)).resize((256,256),Image.Resampling.NEAREST))>0
    audit,mapped=resize_audit(mask,small)
    assert sum(x['fully_lost'] for x in audit['components'])==1
    assert np.array_equal(mask,before) and np.array_equal(mapped>0,small)
    wrong=small.copy();wrong[200,200]=True
    with pytest.raises(ValueError,match='differs'):resize_audit(mask,wrong)


def test_boundary_halo_and_absent_interior_null():
    gt=np.zeros((9,9),bool);gt[4,3:6]=True
    pred=gt.copy();pred[4,5]=False;pred[3,4]=True
    valid=np.ones_like(gt);valid[0]=False
    p0,g0=pred.copy(),gt.copy()
    out=spatial_geometry(gt,pred,valid)
    assert out['regions']['TP']['pixels']==2 and out['regions']['FN']['pixels']==1 and out['regions']['FP']['pixels']==1
    assert out['fp_within_1px_fraction']==1 and out['strata']['interior']['tp_rate'] is None
    assert out['strata']['boundary']['fn_rate']==pytest.approx(1/3)
    assert out['no_prediction_postprocessing'] and np.array_equal(p0,pred) and np.array_equal(g0,gt)


@pytest.mark.parametrize('version',['../escape','','.','C:\\outside','a/b'])
def test_exclusive_destination_refuses_escape(tmp_path,monkeypatch,version):
    monkeypatch.setattr(runner,'DEV_ROOT',tmp_path/'diagnostics')
    with pytest.raises(ValueError):runner.new_directory(version)


def test_exclusive_destination_never_overwrites(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'DEV_ROOT',tmp_path/'diagnostics')
    path=runner.new_directory('fixture_v1')
    with pytest.raises(FileExistsError):runner.new_directory('fixture_v1')
    assert path.is_dir()


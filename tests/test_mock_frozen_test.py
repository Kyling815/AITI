"""Phase7 software tests. Real40 TEST model quality is consumed ONLY by the CLI."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import Mock
import numpy as np
import pytest
import torch
from backend.app.ai.mock_frozen_test import (
    CHECKPOINT_REL,CHECKPOINT_SHA,PREPROCESSING,FrozenMockTestSource,load_frozen_best,
    verify_checkpoint,verify_metadata,build_mvp,make_test_loader,evaluate_test_loader,checked_forward,compute_metrics,
)
from backend.app.ai.mock_model_baseline import tensor_sha256
from backend.app.ai.mock_training_loop import MockMaskedMetrics
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from scripts.evaluate_frozen_mock_test import claim_once
from scripts.mock_frozen_test_artifacts import write_visuals,write_confusion,write_class_csv,compare_validation_test
from tests.mock_frozen_test_fixtures import fixture_source

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def fresh_model():
    return build_mvp().eval().requires_grad_(False)


def metadata():
    return json.loads((ROOT/'docs/training/mock_phase_6_full_training_validation_report.json').read_text(encoding='utf-8'))['best_checkpoint']['metadata']


def test_exact_checkpoint_hash_and_metadata_no_canonical_test_inference():
    verify_checkpoint(ROOT/CHECKPOINT_REL)
    model,meta=load_frozen_best(ROOT/CHECKPOINT_REL)
    assert meta['epoch']==74 and not model.training and all(not p.requires_grad for p in model.parameters())
    assert meta['final_activation']=='Identity'


def test_bad_hash_rejected_before_torch_load(tmp_path,monkeypatch):
    path=tmp_path/'fixture.pt';path.write_bytes(b'not the frozen model')
    load=Mock(side_effect=AssertionError('Must not load after wrong SHA'));monkeypatch.setattr(torch,'load',load)
    with pytest.raises(ValueError,match='BEFORE'):load_frozen_best(path)
    load.assert_not_called()


@pytest.mark.parametrize('key,value',[
    ('epoch',100),('kind','final'),('architecture_version','wrong'),('final_activation','ReLU'),
    ('taxonomy',['background','defect']),('production_eligible',True),('mock_only',False),
    ('manifest_sha256','wrong'),('split_sha256','wrong'),('registered',True),
])
def test_metadata_identity_fail_closed(key,value):
    meta=metadata();meta[key]=value
    with pytest.raises(ValueError):verify_metadata(meta)


def test_canonical_source_metadata_only_test40_no_pixel_decode(monkeypatch):
    monkeypatch.setattr(MockDatasetSource,'__init__',Mock(side_effect=AssertionError('Legacy full audit forbidden')))
    from PIL import Image
    monkeypatch.setattr(Image,'open',Mock(side_effect=AssertionError('Do not decode real TEST in dedicated tests')))
    source=FrozenMockTestSource(ROOT/'Data/Mock_Data')
    assert len(source.records)==40 and all(s.split=='test' for s,_ in source.records)
    for partition in ('train','validation'):
        with pytest.raises(ValueError):source.dataset(partition)
    phase6=json.loads((ROOT/'docs/training/development/mock_phase_6/20261020_full_9class_mvp_recovery_v3/run_config.json').read_text())
    assert PREPROCESSING.model_dump()==phase6['validation_preprocessing']


def test_consumption_claim_is_exclusive_even_after_partial_failure(tmp_path):
    path=tmp_path/'ledger.json';claim_once(path,{'software_fixture':True})
    before=path.read_bytes()
    with pytest.raises(FileExistsError):claim_once(path,{'software_fixture':True})
    assert path.read_bytes()==before


def test_phase6_metric_equivalence_valid_mask_and_no_absent_rewards():
    logits=torch.zeros(1,9,2,3);logits[:,2]=1.
    target=torch.tensor([[[1,2,8],[0,3,8]]]);valid=torch.ones_like(target,dtype=torch.bool);valid[:,:,2]=False
    first=MockMaskedMetrics();first.update(logits,target,valid)
    result=compute_metrics(first)
    modified=logits.clone();modified[:,:,:,2]=9999
    second=MockMaskedMetrics();second.update(modified,target,valid)
    assert result==compute_metrics(second)
    assert result['per_class']['broken_or_loose_yarn']['dice']==0
    assert result['per_class']['foreign_fiber']['dice']==0
    assert result['per_class']['texture_distortion']['dice'] is None
    assert result['per_class']['crease_or_pressure_line']['tp']==1
    assert result['per_class']['crease_or_pressure_line']['fp']==3


def test_actual_cpu_fixture40_no_backward_optimizer_mutation_and_determinism(tmp_path,monkeypatch):
    source=fixture_source(tmp_path/'software_pixels');dataset=source.dataset();model=fresh_model()
    hashes={p.name:p.read_bytes() for p in source.root.iterdir()}
    monkeypatch.setattr(torch.Tensor,'backward',Mock(side_effect=AssertionError('No backward allowed')))
    monkeypatch.setattr(torch.optim.Optimizer,'__init__',Mock(side_effect=AssertionError('No optimizer allowed')))
    first=evaluate_test_loader(model,make_test_loader(dataset),device='cpu')
    second=evaluate_test_loader(model,make_test_loader(dataset),device='cpu')
    assert first==second and first['samples']==40 and first['optimizer_steps']==0
    assert first['model_state_before_sha256']==first['model_state_after_sha256']
    assert all(p.grad is None for p in model.parameters())
    assert hashes=={p.name:p.read_bytes() for p in source.root.iterdir()}
    assert len(first['metrics']['confusion_matrix'])==9
    assert not list(tmp_path.rglob('*.pt'))


@pytest.mark.parametrize('fault',['train','optimizer','nan','inf','mask','valid','normalization','double_normalization','source_after_forward','wrong_partition','count'])
def test_evaluation_fail_closed(tmp_path,monkeypatch,fault):
    source=fixture_source(tmp_path/'software_pixels');dataset=source.dataset();model=fresh_model();handle=None
    if fault=='train':model.train()
    elif fault=='optimizer':model.optimizer=object.__new__(torch.optim.AdamW)
    elif fault in ('nan','inf'):handle=model.head.register_forward_hook(lambda m,a,out:out*float(fault))
    elif fault=='double_normalization':
        handle=model.encoder.conv1.register_forward_pre_hook(lambda m,a:((a[0]-model.rgb_mean)/model.rgb_std,))
    elif fault in ('mask','valid','normalization','wrong_partition'):
        original=type(dataset).__getitem__
        def altered(self,index):
            raw=original(self,index)
            if fault=='mask':raw['mask'][0,0]=9
            elif fault=='valid':raw['valid_pixels'][:]=False
            elif fault=='normalization':raw['image']=(raw['image']-.485)/.229
            else:raw['sample_id']='TRAIN_not_allowed'
            return raw
        monkeypatch.setattr(type(dataset),'__getitem__',altered)
    elif fault=='source_after_forward':
        original=source.check_sample;calls=[]
        def changed(sid):
            calls.append(sid)
            if len(calls)>=2:raise ValueError('Source mask modified')
            return original(sid)
        source.check_sample=changed
    else:dataset.records=dataset.records[:-1]
    try:
        with pytest.raises(ValueError):evaluate_test_loader(model,make_test_loader(dataset),device='cpu')
    finally:
        if handle:handle.remove()


def test_artifacts_and_comparison_from_saved_fixture_predictions_only(tmp_path):
    source=fixture_source(tmp_path/'software_pixels');model=fresh_model();items=[]
    result=evaluate_test_loader(model,make_test_loader(source.dataset()),device='cpu',capture=items.append)
    output=tmp_path/'outputs';output.mkdir()
    visual=write_visuals(output,items)
    assert any('canonical_failure' in x['roles'] for x in visual['examples'])
    assert all(x['partition']=='test' for x in visual['examples'])
    assert all((output/x['directory']/('class_probability_'+str(c)+'.png')).exists()
               for x in visual['examples'] for c in x['gt_class_probability_maps'])
    write_confusion(output/'confusion_matrix_test.png',result)
    write_class_csv(output/'per_class_test_metrics.csv',result)
    comparison=compare_validation_test(result,result)
    assert comparison['aggregates']['macro_foreground_dice']['test_minus_validation']==0
    assert len((output/'per_class_test_metrics.csv').read_text().splitlines())==10

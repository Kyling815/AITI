"""Phase9 artifact/config software fixtures; post_test_development=true, no quality experiment."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch
from backend.app.ai.mock_training_loop import MockMaskedMetrics
from backend.app.ai.mock_mvp_training import augment_metrics
from scripts import run_mock_resolution512 as runner
from scripts.mock_resolution512_artifacts import comparison,write_visualizations,write_curves,write_confusion,write_class_csv


@pytest.mark.parametrize('version',['','../escape','fixture','20261021_resolution512_v2'])
def test_directory_rejects_escape_or_search_versions(tmp_path,monkeypatch,version):
    monkeypatch.setattr(runner,'DEV_ROOT',tmp_path/'mock_phase_9')
    with pytest.raises(ValueError):runner.new_directory(version)


def test_no_overwrite(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'DEV_ROOT',tmp_path/'mock_phase_9')
    runner.new_directory('20261021_resolution512_v1')
    with pytest.raises(FileExistsError):runner.new_directory('20261021_resolution512_v1')


def summary():
    z=torch.zeros(1,9,2,2);y=torch.tensor([[[0,1],[0,0]]]);valid=torch.ones_like(y,dtype=torch.bool)
    metrics=MockMaskedMetrics();metrics.update(z,y,valid);value=augment_metrics(metrics.compute())
    matrix=np.asarray(value['confusion_matrix'])
    for c,row in enumerate(value['per_class'].values()):
        tp=int(matrix[c,c]);row.update(tp=tp,fp=row['predicted_pixels']-tp,fn=row['support']-tp)
    return dict(epoch=1,partition='validation',metrics=value,losses={'total':1.},
        good_images={k:0. for k in ('mean','median','p95','maximum')})


def test_native_count_comparison_exposes_fourfold_area():
    baseline=summary();higher=deepcopy(baseline)
    higher['metrics']['valid_pixels']*=4
    for row in higher['metrics']['per_class'].values():row['support']*=4;row['predicted_pixels']*=4
    result=comparison(baseline,higher)
    for row in result['per_class'].values():
        assert row['predicted_valid_pixel_fraction']['delta']==0 and row['gt_valid_pixel_fraction']['delta']==0
    assert result['valid_pixels']==dict(phase6=4,phase9=16)


def test_native512_visuals_curves_csv_and_scope_flags(tmp_path):
    y=np.zeros((512,512),np.uint8);y[100:103,200]=1
    items=[dict(sample_id='fixture',target=y,prediction=np.zeros_like(y),valid=np.ones_like(y,bool),
        image=np.zeros((512,512,3),np.float32),is_good=False,probabilities=np.full((9,512,512),1/9,np.float32))]
    result=write_visualizations(tmp_path,items);assert result['native_saved_resolution']==512
    with Image.open(tmp_path/'visualizations/fixture/gt_mask.png') as image:
        assert image.size==(512,512) and image.info['post_test_development']=='true'
    with np.load(tmp_path/'visualizations/fixture/probabilities.npz',allow_pickle=False) as data:
        assert data['probabilities'].shape==(9,512,512) and bool(data['post_test_development'])
    value=summary();write_curves(tmp_path/'curves.png',[dict(epoch=1,train=value,validation=value)])
    write_confusion(tmp_path/'confusion.png',value);write_class_csv(tmp_path/'metrics.csv',value,value)
    assert 'post_test_development' in (tmp_path/'metrics.csv').read_text()

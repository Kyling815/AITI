"""NumPy-only Phase 5D unit fixtures; no training or model imports."""

import ast
from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from backend.app.ai.mock_threshold_diagnostic import (
    IDS, THRESHOLDS, VISUAL_THRESHOLDS, STRONG, PARTIAL, WEAK,
    threshold_counts, validate_probability, metrics_from_counts, distribution,
    probability_distributions, sweep, describe, safe_path,
)
from scripts import analyze_mock_threshold_diagnostic as runner

ROOT = Path(__file__).resolve().parents[1]


def sample_arrays():
    valid = np.zeros((256, 256), bool); valid[40:42, 20:22] = True
    target = np.zeros_like(valid); target[40, 20:22] = True
    p = np.zeros((256, 256), np.float32)
    p[40:42, 20:22] = [[0.4, 0.1], [0.4, 0.1]]
    return p, target, valid


def test_exact_fixed_grid_and_no_adaptive_thresholds():
    assert THRESHOLDS == (0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.42,0.44,0.45,0.46,0.47,0.48,0.49,0.50)
    assert VISUAL_THRESHOLDS == (0.30,0.40,0.45,0.50)
    with pytest.raises(ValueError): threshold_counts(*sample_arrays(), 0.401)


def test_known_counts_and_valid_only_metrics():
    result = threshold_counts(*sample_arrays(), 0.30)
    assert {k:result[k] for k in ('tp','fp','tn','fn')} == dict(tp=1,fp=1,tn=1,fn=1)
    assert result['dice'] == result['recall'] == result['precision'] == 0.5
    assert result['iou'] == pytest.approx(1/3)
    assert result['predicted_foreground_pixels'] == 2
    p, target, valid = sample_arrays()
    target[~valid] = True
    assert threshold_counts(p,target,valid,0.30) == result


def test_strict_half_boundary_ties_are_background_and_decimal_comparison_is_float64():
    p, target, valid = sample_arrays()
    p[valid] = np.float32(0.5)
    assert threshold_counts(p,target,valid,0.5)['predicted_foreground_pixels'] == 0
    p[valid] = np.float32(0.1)  # Exact saved float32 is slightly ABOVE nominal 0.10.
    assert threshold_counts(p,target,valid,0.1)['predicted_foreground_pixels'] == 4


@pytest.mark.parametrize('poison', ['dtype','shape','nan','inf','range','padding','empty_valid'])
def test_invalid_maps_fail_closed(poison):
    p, target, valid = sample_arrays()
    if poison == 'dtype': p=p.astype(np.float64)
    if poison == 'shape': p=p[:128]
    if poison == 'nan': p[40,20]=np.nan
    if poison == 'inf': p[40,20]=np.inf
    if poison == 'range': p[40,20]=1.01
    if poison == 'padding': p[0,0]=0.5
    if poison == 'empty_valid': valid[:]=False
    with pytest.raises(ValueError): validate_probability(p,valid)


def test_good_absent_foreground_not_artificial_perfect():
    row=metrics_from_counts(0,0,49152,0)
    assert row['dice'] is row['iou'] is row['recall'] is row['precision'] is None
    fp=metrics_from_counts(0,3,49149,0)
    assert fp['dice']==fp['iou']==0 and fp['recall'] is None


def test_distributions_and_no_fabricated_logits():
    result=distribution([0,1,2,3,4])
    assert result['mean']==result['median']==result['p50']==2
    assert result['p05']==pytest.approx(0.2) and result['p95']==pytest.approx(3.8)
    assert distribution([]) is None
    inputs, probabilities = fixture_inputs()
    result=probability_distributions(inputs,probabilities)
    assert result['raw_logit_margin'] is None and not result['exact_original_gpu_background_probability_available']
    assert result['pooled_probability']['gt_defect']['count']==6
    assert result['pooled_derived_complement_margin']['gt_defect']['mean']==pytest.approx(2*0.4-1,abs=1e-7)


def fixture_inputs():
    inputs, probabilities=[],[]
    for index,sample_id in enumerate(IDS):
        p,target,valid=sample_arrays()
        if index==0: target[:]=False; p[valid]=0.01
        else: p[valid]=0.01; p[target&valid]=0.4
        inputs.append({'sample_id':sample_id,'source_class_id':index,'is_good':index==0,
            'valid':valid,'target':target,'image':np.full((256,256,3),128,np.uint8)})
        probabilities.append(p)
    return inputs,probabilities


def test_full_grid_all_samples_and_descriptive_only_classification():
    inputs,probabilities=fixture_inputs()
    rows=sweep(inputs,probabilities)
    stats=probability_distributions(inputs,probabilities)
    result=describe(rows,stats)
    assert len(rows)==16 and all(len(r['per_image'])==4 for r in rows)
    assert result['classification']==STRONG
    assert result['original_phase5c_gate'].startswith('FAILED') and not result['runtime_threshold_approved']
    assert result['best_descriptive_threshold'] in THRESHOLDS
    partial=deepcopy(rows)
    for row in partial:
        row['reaches_spatial_reference_only_NOT_phase5c_gate']=False
    assert describe(partial,stats)['classification']==PARTIAL
    for row in partial:
        row['good']['predicted_foreground_fraction']=0.1
    assert describe(partial,stats)['classification']==WEAK


@pytest.mark.parametrize('path',['../escape','C:/outside',''])
def test_unsafe_source_paths_rejected(tmp_path,path):
    with pytest.raises(ValueError):safe_path(tmp_path,path)


@pytest.mark.parametrize('version',['../escape','.','','name/subdir'])
def test_unsafe_version_rejected(tmp_path,monkeypatch,version):
    monkeypatch.setattr(runner,'DEV_ROOT',tmp_path/'development')
    with pytest.raises(ValueError):runner.new_directory(version)


def test_exclusive_outputs_and_fixed_visuals(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'DEV_ROOT',tmp_path/'development')
    output=runner.new_directory('software_v1')
    with pytest.raises(FileExistsError):runner.new_directory('software_v1')
    runner.json_new(output/'test.json',{'software_fixture':True})
    with pytest.raises(FileExistsError):runner.json_new(output/'test.json',{})
    inputs,probabilities=fixture_inputs()
    name=runner.write_visuals(output,inputs,probabilities,0.3)
    assert (output/name).is_file()
    with pytest.raises(FileExistsError):runner.write_visuals(output,inputs,probabilities,0.3)


def test_source_modules_do_not_import_training_framework_or_call_training():
    for relative in ('backend/app/ai/mock_threshold_diagnostic.py','scripts/analyze_mock_threshold_diagnostic.py'):
        tree=ast.parse((ROOT/relative).read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node,ast.Import): assert all(n.name.split('.')[0] not in ('torch','torchvision','onnx','faiss') for n in node.names)
            if isinstance(node,ast.ImportFrom): assert not (node.module or '').startswith(('torch','torchvision','onnx','faiss'))
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute): assert node.func.attr not in ('backward','step')


def test_cli_help_no_training_flags(tmp_path):
    process=subprocess.run([sys.executable,str(ROOT/'scripts/analyze_mock_threshold_diagnostic.py'),'--help'],cwd=tmp_path,capture_output=True,text=True,timeout=30)
    assert process.returncode==0 and '--version' in process.stdout
    assert '--epochs' not in process.stdout and '--lr' not in process.stdout

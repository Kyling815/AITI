"""Actual saved maps + exact selected TRAIN GT, no model or training imports."""

import subprocess
import sys
from pathlib import Path

import pytest

from backend.app.ai import mock_threshold_diagnostic as diagnostic

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def source():
    return diagnostic.load_phase5c(ROOT)


def test_actual_source_integrity_and_reproduced_gt_valid_counts(source):
    assert source['integrity']['phase5c_artifacts_verified']==89
    assert source['integrity']['raw_fp32_maps_verified']==24
    assert source['integrity']['original_argmax_reproduced_all_snapshots']
    assert [int(i['target'][i['valid']].sum()) for i in source['inputs']]==[0,85,1024,53]
    assert all(i['valid'].sum()==49152 for i in source['inputs'])
    assert not source['phase5c_result']['overfit_succeeded']
    assert all(not p.flags.writeable for values in source['maps'].values() for p in values)


def test_actual_complete_grid_and_original_half_boundary_stays_failed(source):
    for epoch in diagnostic.EPOCHS:
        rows=diagnostic.sweep(source['inputs'],source['maps'][epoch])
        assert [r['threshold'] for r in rows]==list(diagnostic.THRESHOLDS)
        assert rows[-1]['pooled']==diagnostic.metrics_from_counts(0,0,195446,1162)
        assert all(sum(r['pooled'][k] for k in ('tp','fp','tn','fn'))==196608 for r in rows)


def test_report_or_raw_map_hash_poison_refused_before_analysis(monkeypatch):
    real=diagnostic.sha_file
    def poisoned(path):
        return '0'*64 if str(path).endswith('foreground_probability.npy') else real(path)
    with pytest.raises(ValueError,match='anchor'):
        diagnostic.load_phase5c(ROOT,expected_report_sha256='0'*64)
    monkeypatch.setattr(diagnostic,'sha_file',poisoned)
    with pytest.raises(ValueError,match='artifact SHA256'):
        diagnostic.load_phase5c(ROOT)


def test_actual_selected_mask_hash_poison_refused(monkeypatch):
    real=diagnostic.sha_file
    def poisoned(path):
        return '0'*64 if '/masks/' in Path(path).as_posix() else real(path)
    monkeypatch.setattr(diagnostic,'sha_file',poisoned)
    with pytest.raises(ValueError,match='GT source mask SHA256'):
        diagnostic.load_phase5c(ROOT)


def test_actual_analysis_with_tensor_framework_imports_blocked():
    code='''
import importlib.abc,sys
class BlockTraining(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'torch','torchvision','onnx','faiss'}:
            raise AssertionError('Forbidden training/model framework import: '+fullname)
sys.meta_path.insert(0,BlockTraining())
from backend.app.ai.mock_threshold_diagnostic import load_phase5c,sweep,probability_distributions,describe
from pathlib import Path
source=load_phase5c(Path('.'))
rows=sweep(source['inputs'],source['maps'][100])
description=describe(rows,probability_distributions(source['inputs'],source['maps'][100]))
assert len(rows)==16 and not description['runtime_threshold_approved']
assert not any(n=='torch' or n.startswith('torch.') for n in sys.modules)
print('OFFLINE_NO_MODEL_NO_TRAINING_PASS')
'''
    process=subprocess.run([sys.executable,'-c',code],cwd=ROOT,capture_output=True,text=True,timeout=60)
    assert process.returncode==0,process.stdout+process.stderr
    assert 'OFFLINE_NO_MODEL_NO_TRAINING_PASS' in process.stdout

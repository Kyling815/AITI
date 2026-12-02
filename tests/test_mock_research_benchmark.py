"""Phase11 isolated software contracts. No canonical TEST model-quality evaluation."""
import inspect
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch
from backend.app.ai import mock_research_benchmark as b

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize('partition',['test','TEST','unknown'])
def test_canonical_test_rejected(partition):
    source=b.BenchmarkSource(ROOT/'Data/Mock_Data')
    with pytest.raises(ValueError):source.dataset(partition)


def test_metadata_membership_only_train_val():
    source=b.BenchmarkSource(ROOT/'Data/Mock_Data')
    assert len(source.records)==210
    assert {s.split for s,_ in source.records}=={'train','validation'}
    assert len(source.dataset('train'))==172 and len(source.dataset('validation'))==38
    assert not source.dataset('train').config.train_augmentation


def test_actual_loader_valid_raster_finite_and_good_only_no_ng_decode(monkeypatch):
    source=b.BenchmarkSource(ROOT/'Data/Mock_Data');original=source.check_sample;seen=[]
    def guarded(sample_id,partition):
        seen.append(sample_id);assert source.allowed[sample_id][0].label=='normal';return original(sample_id,partition)
    monkeypatch.setattr(source,'check_sample',guarded)
    rows=b.load_partition(source,'train',good_only=True)
    assert len(rows)==95 and all(r['is_good'] and not r['mask'].any() for r in rows)
    assert len(set(seen))==95 and all(r['gray'].shape==(384,512) for r in rows)
    assert all(r['padding_ltrb']==[0,64,0,64] for r in rows)


def test_actual_validation_loader_and_metric_partition_guard():
    source=b.BenchmarkSource(ROOT/'Data/Mock_Data');rows=b.load_partition(source,'validation')
    assert len(rows)==38 and sum(r['is_good'] for r in rows)==15
    result,masks=b.evaluate_maps(rows,[np.zeros((384,512),np.float32) for _ in rows],0.)
    assert result['image_binary']['fn']==23 and result['image_binary']['tn']==15
    assert result['pixel_binary']['precision'] is None and result['pixel_binary']['recall']==0
    assert masks.shape==(38,384,512) and result['macro_8class'] is None
    row={**rows[0],'partition':'train'}
    with pytest.raises(ValueError):b.evaluate_maps([row],[np.zeros((384,512))],0.)


@pytest.mark.parametrize('counts',[{'tn':0,'tp':-1,'fp':0,'fn':0},{'tp':1}])
def test_bad_counts_rejected(counts):
    with pytest.raises(ValueError):b.binary_metrics(counts)


def test_empty_foreground_is_null_not_perfect_and_fn_zero_precision():
    r=b.binary_metrics(dict(tn=10,tp=0,fp=0,fn=0));assert r['dice'] is None and r['recall'] is None
    r=b.binary_metrics(dict(tn=10,tp=0,fp=1,fn=0));assert r['dice']==0 and r['recall'] is None


def test_binary_taxonomy_confusion_not_multiclass_micro():
    cm=np.zeros((9,9),np.int64);cm[1,3]=7;cm[0,0]=8;cm[0,2]=2;cm[3,0]=1
    r=b.collapsed_confusion(cm);assert r['tp']==7 and r['fp']==2 and r['fn']==1
    assert r['dice']==14/17


def test_image_rule_any_valid_foreground_no_area_filter():
    row=dict(sample_id='s',fabric_id='f',is_good=False,partition='validation',mask=np.zeros((2,2),np.uint8))
    row['mask'][0,0]=1;score=np.zeros((2,2));score[0,0]=1e-12
    r,_=b.evaluate_maps([row],[score],0.)
    assert r['image_binary']['tp']==1 and r['image_binary']['f1']==1


def test_period_fallback_and_axis_max_odd_clamp():
    assert b.period(np.ones(100)) is None
    assert b.select_kernel([dict(period_x=None,period_y=None)])==15
    assert b.select_kernel([dict(period_x=8.,period_y=12.)])==13
    assert b.select_kernel([dict(period_x=90.,period_y=80.)])==31
    value=b.period(np.sin(np.arange(256)*2*np.pi/8));assert value==8


def test_texture_discovery_repeats_supporters_and_no_constant_features():
    rng=np.random.default_rng(3);x=rng.normal(size=(10,25)).astype(np.float32)
    a,meta=b.discover_features(np.concatenate([x,x]));c,other=b.discover_features(np.concatenate([x,x]))
    assert np.array_equal(a,c) and meta==other and sum(meta['supporters'])==20
    with pytest.raises(ValueError):b.discover_features(np.zeros((3,25),np.float32))


def test_actual_texture_cpu_score_finite_deterministic_no_gradient():
    row=b.BenchmarkSource(ROOT/'Data/Mock_Data').dataset('validation')[0]
    rgb=np.round(row['image'].numpy().transpose(1,2,0)*255).astype(np.uint8)
    gray=np.asarray(b.Image.fromarray(rgb[64:448]).convert('L'));x=b.texture_image(gray)
    candidates,_=b.texture_candidates(x,5);features,_=b.discover_features(candidates)
    a=b.texture_score(gray,features,5,torch.device('cpu'));c=b.texture_score(gray,features,5,torch.device('cpu'))
    assert np.array_equal(a,c) and a.shape==(384,512) and np.isfinite(a).all()


def fixture_rows():
    rows=[]
    for i in range(3):
        mask=np.zeros((384,512),np.uint8)
        if i:mask[20,20+i]=i
        rows.append(dict(sample_id=str(i),partition='train',gray=np.full((384,512),120,np.uint8),mask=mask))
    return rows


def test_train_patch_pool_all_positive_and_every_train_image_deterministic():
    rows=fixture_rows();x,y,meta=b.training_patches(rows);xx,yy,other=b.training_patches(rows)
    assert x.shape[1:]==(1,32,32) and int(y.sum())==2
    assert {r['sample_id'] for r in meta}=={'0','1','2'}
    assert np.array_equal(x,xx) and np.array_equal(y,yy) and meta==other
    with pytest.raises(ValueError):b.training_patches([{**rows[0],'partition':'validation'}])


def test_patch_rasterization_preserves_one_cell_binary_label():
    x=np.zeros(192);x[17]=1;y=b.rasterize_patch_scores(x)
    assert y.shape==(384,512) and (y>0).sum()==1024 and (y[32:64,32:64]==1).all()
    with pytest.raises(ValueError):b.rasterize_patch_scores(np.zeros(191))


def test_dcnn_independent_cpu_forward_backprop_and_final_storage(tmp_path):
    torch.manual_seed(42);a=b.ShallowDCNN();torch.manual_seed(42);c=b.ShallowDCNN()
    assert sum(p.numel() for p in a.parameters())==79154
    assert all(torch.equal(v,c.state_dict()[k]) for k,v in a.state_dict().items())
    assert not {v.data_ptr() for v in a.parameters()}&{v.data_ptr() for v in c.parameters()}
    x=torch.rand(2,1,32,32);optimizer=torch.optim.Adam(a.parameters(),lr=.001)
    loss=torch.nn.functional.cross_entropy(a(x),torch.tensor([0,1]));loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in a.parameters());optimizer.step();a.eval()
    path=tmp_path/'software_smoke.pt';torch.save(a.state_dict(),path);c.load_state_dict(torch.load(path,weights_only=True));c.eval()
    with torch.no_grad():assert torch.equal(a(x),c(x)) and a.embed(x).shape==(2,3456)


def test_train_only_scaler_linear_svm_and_saved_parameters():
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    x=np.array([[0.,1.],[1.,0.],[5.,6.],[6.,5.]]);scaler=StandardScaler().fit(x)
    svm=LinearSVC(**b.B_CONFIG['svm'],random_state=42).fit(scaler.transform(x),[0,0,1,1])
    assert np.array_equal(svm.predict(scaler.transform(x)),[0,0,1,1])
    assert np.allclose(svm.decision_function(scaler.transform(x)),scaler.transform(x)@svm.coef_[0]+svm.intercept_[0])


def test_proposed_inference_has_no_training_or_optimizer_calls():
    from scripts.run_mock_phase11 import proposed_inference
    body=inspect.getsource(proposed_inference)
    assert '.backward(' not in body and '.step(' not in body and '.train(' not in body
    assert 'torch.inference_mode()' in body and 'confusion_parity_exact=True' in body


def test_frozen_best_evidence_supports_phase9_manifest_without_result_digest():
    from scripts.run_mock_phase11 import frozen_evidence_rows,P10
    rows=frozen_evidence_rows(json.loads(P10.read_text(encoding='utf-8')))
    assert [r['seed'] for r in rows]==[42,1337,2026]
    assert [r['best_epoch'] for r in rows]==[100,100,99]
    assert all(len(r['checkpoint_sha256'])==64 for r in rows)


def test_actual_eager_cuda_both_baseline_software_smokes():
    python=ROOT/'.venv-gpu/Scripts/python.exe'
    code="""import torch,numpy as np;from backend.app.ai import mock_research_benchmark as b
torch.set_num_threads(2);assert torch.cuda.is_available();torch.manual_seed(42)
m=b.ShallowDCNN().cuda();x=torch.rand(2,1,32,32,device='cuda');o=torch.optim.Adam(m.parameters(),lr=.001)
loss=torch.nn.functional.cross_entropy(m(x),torch.tensor([0,1],device='cuda'));loss.backward()
assert all(torch.isfinite(p.grad).all() for p in m.parameters());o.step()
rng=np.random.default_rng(0);gray=rng.integers(0,255,(384,512),dtype=np.uint8)
c,_=b.texture_candidates(b.texture_image(gray),5);f,_=b.discover_features(c)
s=b.texture_score(gray,f,5,torch.device('cuda'));assert s.shape==(384,512) and np.isfinite(s).all()
print('PHASE11_EAGER_CUDA_FP32_SOFTWARE_SMOKES_PASS')"""
    result=subprocess.run([str(python),'-c',code],cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'PHASE11_EAGER_CUDA_FP32_SOFTWARE_SMOKES_PASS' in result.stdout

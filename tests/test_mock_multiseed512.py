"""Phase10 replication contracts. No TEST image decoding, no trained historical weights."""
import ast
import inspect
import json
from pathlib import Path
import subprocess
import sys
import math
import pytest
import torch
from torch.utils.data import DataLoader
from backend.app.ai import mock_multiseed512 as p
from backend.app.ai import mock_resolution512 as old
from backend.app.ai.mock_mvp_training import build_mvp,state_digest,CLASSES
from backend.app.ai.mock_training_loop import build_mock_optimizer,MockMaskedLoss
from backend.app.ai.mock_model_baseline import tensor_sha256
from scripts.run_mock_multiseed512 import frozen_contract,BASELINE

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def threads():
    before=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize('seed',[42,0,-1,True,1338,'1337'])
def test_forbid_unapproved_run_seeds(seed):
    with pytest.raises(ValueError):p.check_seed(seed)


def test_exact_epoch_ast_only_seed_guard_changed():
    a=ast.parse(inspect.getsource(old.epoch_512));b=ast.parse(inspect.getsource(p.epoch_replication))
    a.body[0].name='epoch_replication'
    class SeedGuard(ast.NodeTransformer):
        def visit_Constant(self,node):
            return ast.parse('loader.dataset.config.seed',mode='eval').body if type(node.value) is int and node.value==42 else node
    a=SeedGuard().visit(a)
    assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)


def test_seed42_no_forward_initialization_control_matches_frozen_phase9():
    model=p.build_seeded(42);baseline=build_mvp()
    assert state_digest(model)==state_digest(baseline)
    recorded=json.loads((BASELINE/'run_config.json').read_text())['initialization_control']['fresh_state_sha256']
    assert state_digest(model)==recorded
    assert sum(v.numel() for v in model.parameters())==12461017


def test_new_seed_initialization_independent_reproducible_same_pretrained_encoder():
    a,b,c=p.build_seeded(1337),p.build_seeded(2026),p.build_seeded(1337)
    assert state_digest(a)==state_digest(c) and state_digest(a)!=state_digest(b)
    assert all(torch.equal(v,b.encoder.state_dict()[k]) for k,v in a.encoder.state_dict().items())
    assert not torch.equal(a.head.weight,b.head.weight)
    assert not {v.untyped_storage().data_ptr() for v in a.parameters()} & {v.untyped_storage().data_ptr() for v in b.parameters()}
    assert torch.equal(a.rgb_mean,b.rgb_mean) and torch.equal(a.rgb_std,b.rgb_std)


@pytest.mark.parametrize('seed',[1337,2026])
def test_frozen_contract_only_seed_differs(seed):
    reference=json.loads((BASELINE/'run_config.json').read_text());contract=frozen_contract(seed)
    for key,value in contract.items():
        if key=='seed':assert value==seed
        elif key.endswith('_preprocessing'):
            assert {k:v for k,v in value.items() if k!='seed'}=={k:v for k,v in reference[key].items() if k!='seed'}
            assert value['seed']==seed
        else:assert value==reference[key]


@pytest.mark.parametrize('partition',['test','TEST','unknown'])
def test_source_rejects_test(partition):
    source=p.ReplicationSource(ROOT/'Data/Mock_Data',1337)
    with pytest.raises(ValueError):source.dataset(partition)


def test_validation_tensors_identical_and_train_seed_changes_randomness():
    a=p.ReplicationSource(ROOT/'Data/Mock_Data',1337);b=p.ReplicationSource(ROOT/'Data/Mock_Data',2026)
    va,vb=a.dataset('validation'),b.dataset('validation')
    for key in ('image','mask','valid_pixels'):assert tensor_sha256(va[0][key])==tensor_sha256(vb[0][key])
    ta,tb=a.dataset('train'),b.dataset('train');ta.set_epoch(1);tb.set_epoch(1)
    assert not torch.equal(ta[0]['image'],tb[0]['image'])
    la,lb=p.make_loader(ta,epoch=1),p.make_loader(tb,epoch=1)
    assert la.generator.initial_seed()==1338 and lb.generator.initial_seed()==2027
    assert list(la.sampler)!=list(lb.sampler)
    assert p.ReplicationDataset.__getitem__ is old.ResolutionDataset.__getitem__


def one_loader(dataset,epoch):
    dataset.set_epoch(epoch if dataset.partition=='train' else 0)
    index=next(i for i,(s,_) in enumerate(dataset.records) if s.label!='normal')
    return DataLoader(dataset,batch_size=1,sampler=[index],num_workers=0,
        generator=torch.Generator().manual_seed(dataset.config.seed+dataset.epoch))


def test_actual_cpu_training_validation_and_own_checkpoint_roundtrip(tmp_path):
    model=p.build_seeded(1337);source=p.ReplicationSource(ROOT/'Data/Mock_Data',1337);opt=build_mock_optimizer(model)
    before=state_digest(model)
    train=p.epoch_replication(model,one_loader(source.dataset('train'),1),device='cpu',epoch=1,optimizer=opt,max_batches=1)
    assert train['optimizer_steps']==1 and train['finite_gradient_parameter_tensors']==92
    assert state_digest(model)!=before and train['normalization_count']==1
    assert train['input_shape']==[1,3,512,512] and train['logits_shape']==[1,9,512,512]
    val=source.dataset('validation')
    first=p.epoch_replication(model,one_loader(val,1),device='cpu',epoch=1,max_batches=1)
    second=p.epoch_replication(model,one_loader(val,1),device='cpu',epoch=1,max_batches=1)
    assert first==second and first['validation_no_grad_verified']
    folder=tmp_path/'mock_phase_10'/'version'/'seed1337';folder.mkdir(parents=True)
    with pytest.raises(ValueError):p.metadata(1337,1,first,'best','version')
    full=p.epoch_replication(model,p.make_loader(val,epoch=1),device='cpu',epoch=1)
    assert full['samples']==38 and not full['software_smoke_only']
    meta=p.metadata(1337,1,full,'best','version');p.save_checkpoint(folder/'best_checkpoint.pt',model,meta)
    other=p.build_seeded(1337);p.load_checkpoint(folder/'best_checkpoint.pt',other,seed=1337,kind='best')
    assert state_digest(other)==state_digest(model)


def test_loader_seed_and_loss_drift_fail_closed_before_update():
    model=p.build_seeded(2026);source=p.ReplicationSource(ROOT/'Data/Mock_Data',2026);opt=build_mock_optimizer(model)
    loader=one_loader(source.dataset('train'),1);loader.generator.manual_seed(42)
    before=state_digest(model)
    with pytest.raises(ValueError,match='seed mismatch'):p.epoch_replication(model,loader,device='cpu',epoch=1,optimizer=opt,max_batches=1)
    opt.param_groups[0]['lr']=1e-3
    with pytest.raises(ValueError):p.epoch_replication(model,one_loader(source.dataset('train'),1),device='cpu',epoch=1,optimizer=opt,max_batches=1)
    assert state_digest(model)==before


@pytest.mark.parametrize('path,seed',[(BASELINE/'best_checkpoint.pt',1337),
    (ROOT/'docs/training/development/mock_phase_10/v/seed42/best_checkpoint.pt',42),
    (ROOT/'docs/training/development/mock_phase_10/v/seed1337/best_checkpoint.pt',2026)])
def test_no_historical_or_cross_seed_warm_start_path(path,seed):
    with pytest.raises(ValueError):p.check_path(path,seed,'best')


def test_population_statistics_and_nulls_not_fake_zero():
    result=p.statistics([1.,2.,3.]);assert result['mean']==2 and result['std']==pytest.approx(math.sqrt(2/3))
    result=p.statistics([None,2.,4.]);assert result['n_null']==1 and result['mean']==3 and result['std']==1
    assert p.statistics([None,None,None])['mean'] is None
    with pytest.raises(ValueError):p.statistics([float('nan')])


def test_summary_requires_all_seeds_and_keeps_no_best_seed():
    with pytest.raises(ValueError):p.summarize([])
    with pytest.raises(ValueError):p.summarize([dict(seed=42)]*3)
    metric=json.loads((BASELINE/'best_metrics.json').read_text())
    rows=[dict(seed=s,best=metric,final=metric) for s in (2026,42,1337)]
    summary=p.summarize(rows)
    assert summary['seed_order']==[42,1337,2026] and not summary['best_seed_selected']
    assert summary['best']['aggregate']['macro_foreground_dice']['std']==0
    assert summary['best']['coverage_per_seed'][0]['recall_gt0']==8
    assert len(summary['best']['per_class'])==8


def test_eager_cuda_fp32_actual_replication_model_training_smoke():
    # Separate approved GPU environment. Not a full run, not seed42, no TEST/old weights.
    code="""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch
from pathlib import Path
from backend.app.ai.mock_multiseed512 import *
from backend.app.ai.mock_training_loop import build_mock_optimizer
from torch.utils.data import DataLoader
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
assert torch.cuda.is_available() and '3050' in torch.cuda.get_device_name(0)
model=build_seeded(1337).to('cuda');source=ReplicationSource(Path('Data/Mock_Data'),1337)
dataset=source.dataset('train');dataset.set_epoch(1)
index=next(i for i,(s,_) in enumerate(dataset.records) if s.label!='normal')
loader=DataLoader(dataset,batch_size=1,sampler=[index],generator=torch.Generator().manual_seed(1338))
result=epoch_replication(model,loader,device='cuda',epoch=1,optimizer=build_mock_optimizer(model),max_batches=1)
assert result['optimizer_steps']==1 and result['finite_gradient_parameter_tensors']==92
assert result['fp32'] and result['input_shape']==[1,3,512,512] and result['logits_shape']==[1,9,512,512]
print('EAGER CUDA FP32 REPLICATION SMOKE PASS')
"""
    result=subprocess.run([str(ROOT/'.venv-gpu/Scripts/python.exe'),'-c',code],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'SMOKE PASS' in result.stdout

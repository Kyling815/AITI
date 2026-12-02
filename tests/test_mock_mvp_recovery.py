"""Recovery software fixtures only; no model-quality or held-out TEST evidence."""
from copy import deepcopy
import json
import inspect
import hashlib
import os
from pathlib import Path
import random
import subprocess

import numpy as np
import pytest
import torch

from backend.app.ai.mock_mvp_training import build_mvp, checkpoint_metadata, save_checkpoint, state_digest
from backend.app.ai.mock_training_loop import build_mock_optimizer
from scripts.mock_mvp_recovery import save_training_state, restore_training_state


def fixture_run(tmp_path,device='cpu'):
    output=tmp_path/'mock_phase_6'/'software_fixture';output.mkdir(parents=True)
    model=build_mvp().to(device);optimizer=build_mock_optimizer(model)
    # Deliberately small temporary optimizer exercise, NOT a real full epoch.
    model.head.weight.sum().backward();optimizer.step();optimizer.zero_grad(set_to_none=True)
    valid={'partition':'validation','epoch':1,'samples':38,'optimizer_steps':0,'software_smoke_only':False,
           'metrics':{'macro_foreground_dice':.1,'macro_foreground_f1':.1},'losses':{'total':1.}}
    train={'partition':'train','samples':172,'optimizer_steps':172,'software_smoke_only':False}
    history=[{'epoch':0,'train':None,'validation':deepcopy(valid)},
             {'epoch':1,'train':train,'validation':valid}]
    metadata=checkpoint_metadata(1,valid,'best','software_fixture')
    save_checkpoint(output/'best_checkpoint.pt',model,metadata)
    config={'version':'software_fixture','software_fixture':True};environment={'fixture':'cpu'}
    kwargs=dict(history=history,best_epoch=1,config=config,environment=environment,
                duration_seconds=1.,training_vram={},resume_count=0)
    save_training_state(output,model,optimizer,**kwargs)
    return output,model,optimizer,kwargs


def _tree_equal(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(_tree_equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(_tree_equal(x,y) for x,y in zip(a,b))
    return a==b


def test_exact_model_adamw_rng_and_next_step_recovery(tmp_path):
    previous_threads=torch.get_num_threads();torch.set_num_threads(2)
    try:
        output,model,optimizer,kw=fixture_run(tmp_path)
        expected_rng=(random.random(),np.random.random(),torch.rand(5))
        restored=build_mvp();other=build_mock_optimizer(restored)
        result=restore_training_state(output,restored,other,config=kw['config'],environment=kw['environment'])
        actual_rng=(random.random(),np.random.random(),torch.rand(5))
        assert actual_rng[:2]==expected_rng[:2] and torch.equal(actual_rng[2],expected_rng[2])
        assert result['epoch']==1 and result['resume_count']==0
        assert state_digest(model)==state_digest(restored)
        assert _tree_equal(optimizer.state_dict(),other.state_dict())
        for current,opt in ((model,optimizer),(restored,other)):
            current.head.weight.square().sum().backward();opt.step();opt.zero_grad(set_to_none=True)
        assert state_digest(model)==state_digest(restored)
        assert _tree_equal(optimizer.state_dict(),other.state_dict())
        assert len((output/'epochs.jsonl').read_text().splitlines())==2
    finally:torch.set_num_threads(previous_threads)


@pytest.mark.parametrize('fault',['config','environment','nan_optimizer','test','history','bn','optimizer_lr','completed'])
def test_resume_rejects_mismatch_without_mutating_model(tmp_path,fault):
    output,_,_,kw=fixture_run(tmp_path)
    path=output/'last_training_state.pt'
    payload=torch.load(path,map_location='cpu',weights_only=True)
    config,environment=deepcopy(kw['config']),deepcopy(kw['environment'])
    if fault=='config':config['changed']=True
    elif fault=='environment':environment['changed']=True
    elif fault=='nan_optimizer':next(iter(payload['optimizer_state']['state'].values()))['exp_avg'].fill_(float('nan'))
    elif fault=='test':payload['test_evaluated']=True
    elif fault=='history':payload['history'][1]['train']['partition']='test'
    elif fault=='bn':payload['model_state']['encoder.bn1.running_mean'].add_(1.)
    elif fault=='optimizer_lr':payload['optimizer_state']['param_groups'][0]['lr']=.1
    else:(output/'result.json').touch()
    torch.save(payload,path)
    model=build_mvp();optimizer=build_mock_optimizer(model);before=state_digest(model)
    with pytest.raises(ValueError):restore_training_state(output,model,optimizer,config=config,environment=environment)
    assert state_digest(model)==before and not optimizer.state


def test_snapshot_is_atomic_and_recovers_consistent_best_and_history(tmp_path,monkeypatch):
    output,model,optimizer,kw=fixture_run(tmp_path)
    path=output/'last_training_state.pt';before=path.read_bytes()
    import scripts.mock_mvp_recovery as recovery
    replace=recovery.os.replace
    monkeypatch.setattr(recovery.os,'replace',lambda *args:(_ for _ in ()).throw(OSError('Interrupted commit fixture')))
    with pytest.raises(OSError):save_training_state(output,model,optimizer,**kw)
    assert path.read_bytes()==before
    monkeypatch.setattr(recovery.os,'replace',replace)
    (output/'epochs.jsonl').touch()
    # BEST can be ahead of the committed state after interruption between writes.
    with torch.no_grad():model.head.bias.add_(10.)
    save_checkpoint(output/'best_checkpoint.pt',model,checkpoint_metadata(1,kw['history'][1]['validation'],'best','software_fixture'))
    restore_training_state(output,model,optimizer,config=kw['config'],environment=kw['environment'])
    payload=torch.load(output/'best_checkpoint.pt',map_location='cpu',weights_only=True)
    saved=torch.load(path,map_location='cpu',weights_only=True)
    assert _tree_equal(payload,saved['best_checkpoint'])
    assert not torch.any(model.head.bias>9.)


def test_recovery_cannot_write_outside_scoped_research_directory(tmp_path):
    model=build_mvp();optimizer=build_mock_optimizer(model)
    with pytest.raises(ValueError,match='Scoped'):
        save_training_state(tmp_path,model,optimizer,history=[],best_epoch=1,config={},environment={},
                            duration_seconds=0.,training_vram={})


def test_actual_cuda_optimizer_rng_and_next_update_recovery():
    root=Path(__file__).resolve().parents[1]
    # Temporary software fixtures exercise recovery, NOT full-epoch model quality.
    code='''
import json,random,tempfile
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from scripts.mock_mvp_recovery import restore_training_state,save_training_state
from backend.app.ai.mock_mvp_training import build_mvp,state_digest,checkpoint_metadata,save_checkpoint
from backend.app.ai.mock_training_loop import build_mock_optimizer
# inline software fixtures without importing pytest into the GPU environment
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
assert torch.cuda.is_available() and '3050' in torch.cuda.get_device_name(0)
with tempfile.TemporaryDirectory(prefix='mock-mvp-recovery-cuda-fixture-') as temp:
 output,model,optimizer,kw=fixture_run(Path(temp),device='cuda')
 expected=torch.rand(8,device='cuda')
 restored=build_mvp().to('cuda');other=build_mock_optimizer(restored)
 result=restore_training_state(output,restored,other,config=kw['config'],environment=kw['environment'])
 assert torch.equal(expected,torch.rand(8,device='cuda'))
 assert state_digest(model)==state_digest(restored)
 assert _tree_equal(optimizer.state_dict(),other.state_dict())
 for current,opt in ((model,optimizer),(restored,other)):
  current.head.weight.square().sum().backward();opt.step();opt.zero_grad(set_to_none=True)
 assert state_digest(model)==state_digest(restored)
 assert _tree_equal(optimizer.state_dict(),other.state_dict())
 assert result['test_evaluated'] is False and result['production_eligible'] is False
print(json.dumps({'eager_cuda_adamw_recovery':True,'rng_restored':True,'next_step_bitwise_equal':True}))
'''
    code=code.replace('# inline software fixtures without importing pytest into the GPU environment',
                      inspect.getsource(fixture_run)+'\n'+inspect.getsource(_tree_equal))
    process=subprocess.run([str(root/'.venv-gpu/Scripts/python.exe'),'-c',code],cwd=root,
        env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'),capture_output=True,text=True,timeout=180)
    assert process.returncode==0,process.stdout+process.stderr
    assert json.loads(process.stdout.strip().splitlines()[-1])['next_step_bitwise_equal']


@pytest.mark.parametrize('change',[None,'loss','learning_rate','environment'])
def test_recovery_fork_preserves_parent_and_learning_contract(tmp_path,change):
    from scripts.mock_mvp_recovery import fork_training_state
    parent,model,optimizer,kw=fixture_run(tmp_path)
    (parent/'run_config.json').write_text(json.dumps(kw['config']))
    (parent/'environment.json').write_text(json.dumps(kw['environment']))
    (parent/'failure.json').write_text(json.dumps({'software_fixture':True,'reason':'file-lock fixture'}))
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in parent.iterdir()}
    output=parent.parent/'software_fixture_recovery';output.mkdir()
    config=deepcopy(kw['config']);config['version']=output.name
    config['recovery_provenance']={'parent_version':parent.name,'snapshot_sha256':hashes['last_training_state.pt']}
    environment=deepcopy(kw['environment'])
    if change=='loss':config['loss']='changed'
    elif change=='learning_rate':config['encoder_lr']=1e-2
    elif change=='environment':environment['changed']=True
    if change:
        with pytest.raises(ValueError,match='contract'):fork_training_state(parent,output,config=config,environment=environment)
    else:
        fork_training_state(parent,output,config=config,environment=environment)
        restored=build_mvp();other=build_mock_optimizer(restored)
        recovered=restore_training_state(output,restored,other,config=config,environment=environment)
        assert state_digest(restored)==state_digest(model)
        assert _tree_equal(other.state_dict(),optimizer.state_dict())
        assert recovered['best_checkpoint']['metadata']['run_version']==output.name
    assert hashes=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in parent.iterdir()}

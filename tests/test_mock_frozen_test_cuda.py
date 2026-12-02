"""Eager CUDA software fixture only; NEVER canonical40 TEST evaluation."""
import json
import os
from pathlib import Path
import subprocess


def test_cuda_fp32_fixture_no_updates_no_backward():
    root=Path(__file__).resolve().parents[1]
    code='''
import json,tempfile
from pathlib import Path
from unittest.mock import Mock,patch
import torch
from tests.mock_frozen_test_fixtures import fixture_source
from backend.app.ai.mock_frozen_test import build_mvp,make_test_loader,evaluate_test_loader
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
assert torch.cuda.is_available() and '3050' in torch.cuda.get_device_name(0)
with tempfile.TemporaryDirectory(prefix='mock-phase7-cuda-software-fixture-') as directory:
 source=fixture_source(Path(directory));model=build_mvp().eval().requires_grad_(False).to('cuda')
 with patch.object(torch.Tensor,'backward',side_effect=AssertionError('Backward forbidden')),patch.object(torch.optim.Optimizer,'__init__',side_effect=AssertionError('Optimizer forbidden')):
  result=evaluate_test_loader(model,make_test_loader(source.dataset()),device='cuda')
 assert result['samples']==40 and result['no_grad'] and result['optimizer_steps']==0
 assert result['model_state_before_sha256']==result['model_state_after_sha256']
print(json.dumps({'eager_cuda_fp32':True,'software_fixture_only':True}))
'''
    process=subprocess.run([str(root/'.venv-gpu/Scripts/python.exe'),'-c',code],cwd=root,
        env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'),capture_output=True,text=True,timeout=180)
    assert process.returncode==0,process.stdout+process.stderr
    assert json.loads(process.stdout.strip().splitlines()[-1])['software_fixture_only']

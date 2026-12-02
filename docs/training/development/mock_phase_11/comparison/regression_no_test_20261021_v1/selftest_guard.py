"""Exercise I/O guards on TEMP synthetic files, NEVER canonical TEST payloads."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5]

results=[]
with tempfile.TemporaryDirectory(prefix='phase11-policy-synthetic-selftest-') as value:
    root=Path(value);data=root/'Data';data.mkdir();denied=data/'synthetic_forbidden.bin';allowed=data/'synthetic_allowed.bin'
    denied.write_bytes(b'SYNTHETIC_GUARD_FIXTURE');allowed.write_bytes(b'SYNTHETIC_ALLOWED')
    st=denied.stat();policy=root/'policy.json'
    policy.write_text(json.dumps(dict(root=str(root),data_root=str(data),evidence_dir=str(root),
        deny_physical_paths=[os.path.normcase(str(denied.resolve()))],deny_file_identities=[[st.st_dev,st.st_ino]])),encoding='utf-8')
    code="""import json,os,pathlib,numpy as np
from no_test_guard import forbidden
base=pathlib.Path(os.environ['SYNTHETIC_GUARD_ROOT']);p=base/'Data/synthetic_forbidden.bin';a=base/'Data/synthetic_allowed.bin'
assert forbidden(p) and not forbidden(a)
checks=[]
for label,action in [('builtin_open',lambda:open(p,'rb')),('path_read_bytes',lambda:p.read_bytes()),('numpy_fromfile',lambda:np.fromfile(p,dtype=np.uint8))]:
 try:action()
 except PermissionError:checks.append(label)
 else:raise AssertionError('Guard failed: '+label)
try:import cv2
except ModuleNotFoundError:cv2=None
if cv2 is not None:
 try:cv2.imread(str(p))
 except PermissionError:checks.append('opencv_imread')
 else:raise AssertionError('OpenCV guard failed')
assert a.read_bytes()==b'SYNTHETIC_ALLOWED'
print(json.dumps(dict(passed=True,checks=checks)))
"""
    env={**os.environ,'PHASE11_NO_TEST_POLICY':str(policy),'PYTHONPATH':str(HERE)+os.pathsep+str(ROOT),'SYNTHETIC_GUARD_ROOT':str(root)}
    for name in ('.venv','.venv-gpu'):
        run=subprocess.run([str(ROOT/name/'Scripts/python.exe'),'-c',code],cwd=ROOT,env=env,capture_output=True,text=True,timeout=90)
        if run.returncode:raise RuntimeError(run.stdout+run.stderr)
        results.append(dict(environment=name,**json.loads(run.stdout)))
with (HERE/'guard_selftest.json').open('x',encoding='utf-8') as f:json.dump(dict(passed=True,synthetic_temp_files_only=True,canonical_test_payloads_opened=0,results=results),f,indent=2)
print(json.dumps(dict(guard_selftest_pass=True,environments=results)))

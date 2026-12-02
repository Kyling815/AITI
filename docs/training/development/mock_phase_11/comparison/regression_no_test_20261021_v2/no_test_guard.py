"""Process-local regression I/O policy, NOT an OS security sandbox.

Fail on forbidden payload opens; never turn an unexpected read into silent SKIP.
Propagated via temporary PYTHONPATH/sitecustomize to Python worker processes.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

_installed=False;_spec=None;_denied=set();_identities=set();_local=threading.local();_log=None


def canonical(path):
    if isinstance(path,int):return None
    try:return os.path.normcase(os.path.normpath(os.path.realpath(os.path.abspath(os.fsdecode(os.fspath(path))))))
    except (TypeError,ValueError):return None


def forbidden(path):
    value=canonical(path)
    if value in _denied:return True
    if value and value.startswith(os.path.normcase(_spec['data_root'])+os.sep):
        try:
            st=os.stat(value)
            return (st.st_dev,st.st_ino) in _identities
        except OSError:return False
    return False


def log(event,**fields):
    if getattr(_local,'logging',False):return
    _local.logging=True
    try:
        with open(_log,'a',encoding='utf-8') as stream:stream.write(json.dumps(dict(event=event,pid=os.getpid(),time_ns=time.time_ns(),**fields),ensure_ascii=False)+'\n')
    finally:_local.logging=False


def check(path,operation='open'):
    if forbidden(path):
        log('FORBIDDEN_PAYLOAD_ATTEMPT_BLOCKED',path=canonical(path),operation=operation)
        raise PermissionError('PHASE11_NO_CANONICAL_TEST: forbidden payload I/O, STOP; do not dynamically hide as skipped')


def audit(event,args):
    if getattr(_local,'logging',False):return
    if event=='open':
        check(args[0]);value=canonical(args[0])
        if value and value.startswith(os.path.normcase(_spec['data_root'])+os.sep):log('ALLOWED_DATA_OPEN',path=value)
    elif event=='subprocess.Popen':
        executable,argv,cwd,env=args
        if 'python' in os.path.basename(str(executable)).lower():
            child=os.environ if env is None else env
            if child.get('PHASE11_NO_TEST_POLICY')!=os.environ.get('PHASE11_NO_TEST_POLICY') or str(Path(__file__).parent) not in child.get('PYTHONPATH',''):
                log('UNGUARDED_PYTHON_CHILD_BLOCKED',executable=str(executable))
                raise PermissionError('Phase11 Python subprocess must inherit strict no-TEST policy')


def install():
    global _installed,_spec,_denied,_identities,_log
    if _installed:return
    path=Path(os.environ['PHASE11_NO_TEST_POLICY']);raw=path.read_bytes();_spec=json.loads(raw)
    _denied=set(_spec['deny_physical_paths']);_identities={tuple(x) for x in _spec['deny_file_identities']}
    _log=str(Path(_spec['evidence_dir'])/f'guard_{os.getpid()}.jsonl')
    sys.addaudithook(audit);_installed=True
    log('GUARD_INSTALLED',policy_sha256=hashlib.sha256(raw).hexdigest(),denied_paths=len(_denied))
    # Defense in depth for native C/C++ image/file entry points not guaranteed to
    # emit Python's open event. Outputs for allowed inputs remain unchanged.
    import numpy as np
    original=np.fromfile
    def fromfile(file,*args,**kwargs):check(file,'numpy.fromfile');return original(file,*args,**kwargs)
    np.fromfile=fromfile
    try:import cv2
    except ModuleNotFoundError:cv2=None
    if cv2 is not None:
        for name in ('imread','imreadmulti'):
            original_cv=getattr(cv2,name,None)
            if original_cv is not None:
                def wrapped(filename,*args,_original=original_cv,_name=name,**kwargs):check(filename,'cv2.'+_name);return _original(filename,*args,**kwargs)
                setattr(cv2,name,wrapped)
    log('GUARD_ENTRY_POINTS_READY',numpy_fromfile=True,opencv_readers=cv2 is not None)

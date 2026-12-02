"""Phase9-only detached training then historical software regression; post_test_development=true."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.app.ai.mock_checkpoint_io import atomic_write


def supervise(version,preflight,dedicated_log,resolution_audit):
    if not re.fullmatch(r'[0-9]{8}_resolution512_v1',version):raise ValueError('Fixed safe version required')
    control=ROOT/'docs/training/development/mock_phase_9_jobs'/version;control.mkdir(parents=True,exist_ok=False)
    state=dict(version=version,pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),automatic_retries=0,
        post_test_development=True,mock_only=True,production_eligible=False,test_evaluated=False,phase10_started=False)
    def update(stage,**fields):
        state.update(stage=stage,**fields);encoded=(json.dumps(state,indent=2)+'\n').encode()
        atomic_write(control/'status.json',lambda stream:stream.write(encoded));print(json.dumps(state),flush=True)
    try:
        update('TRAINING')
        with (control/'training.log').open('x',encoding='utf-8') as stream:
            stream.write('post_test_development=true;512 whole-image; Phase6 loss; TRAIN/VAL only; no fallback\n');stream.flush()
            args=[str(ROOT/'.venv-gpu/Scripts/python.exe'),'-u',str(ROOT/'scripts/run_mock_resolution512.py'),'--version',version]
            for name,value in (('--preflight',preflight),('--dedicated-log',dedicated_log),('--resolution-audit',resolution_audit)):
                args.extend([name,str(Path(value).resolve())])
            result=subprocess.run(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=False)
        if result.returncode:
            update('PHASE9_BLOCKED_BY_GPU_MEMORY' if result.returncode==75 else 'TRAINING_FAILED',training_returncode=result.returncode)
            return result.returncode
        update('SOFTWARE_REGRESSION',training_returncode=0)
        with (control/'regression.log').open('x',encoding='utf-8') as stream:
            stream.write('post_test_development=true; historical SOFTWARE CONTRACTS only; no Phase9 weights on TEST\n');stream.flush()
            result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-u',str(ROOT/'scripts/check_phase0_baseline.py'),
                '--regression','--frontend'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=False)
        update('AWAITING_EVIDENCE_REVIEW' if result.returncode==0 else 'REGRESSION_FAILED',regression_returncode=result.returncode,
            finished_utc=datetime.now(timezone.utc).isoformat());return result.returncode
    except Exception as exc:update('SUPERVISOR_FAILED',reason=str(exc));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--version',required=True)
    parser.add_argument('--preflight',required=True);parser.add_argument('--dedicated-log',required=True);parser.add_argument('--resolution-audit',required=True)
    args=parser.parse_args();sys.exit(supervise(args.version,args.preflight,args.dedicated_log,args.resolution_audit))

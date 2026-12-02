"""Phase8 detached job, no retries; post_test_development=true. TRAIN/VAL only."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.app.ai.mock_checkpoint_io import atomic_write


def supervise(version,preflight,dedicated_log):
    if not re.fullmatch(r'[0-9]{8}_balanced_ce_v1',version):raise ValueError('Fixed safe version required')
    control=ROOT/'docs/training/development/mock_phase_8_jobs'/version
    control.mkdir(parents=True,exist_ok=False)
    status=dict(post_test_development=True,mock_only=True,production_eligible=False,test_evaluated=False,
        version=version,pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),automatic_retries=0)
    def update(stage,**extra):
        status.update(stage=stage,**extra)
        data=(json.dumps(status,indent=2)+'\n').encode()
        atomic_write(control/'status.json',lambda stream:stream.write(data))
        print(json.dumps(status),flush=True)
    try:
        update('TRAINING')
        with (control/'training.log').open('x',encoding='utf-8') as stream:
            stream.write('post_test_development=true; TRAIN/VAL ONLY; no canonical TEST evaluation\n');stream.flush()
            process=subprocess.run([str(ROOT/'.venv-gpu/Scripts/python.exe'),'-u',str(ROOT/'scripts/run_mock_balanced_ce.py'),
                '--version',version,'--preflight',str(Path(preflight).resolve()),'--dedicated-log',str(Path(dedicated_log).resolve())],
                cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=False)
        if process.returncode:
            update('TRAINING_FAILED',training_returncode=process.returncode);return process.returncode
        update('SOFTWARE_REGRESSION',training_returncode=0)
        with (control/'regression.log').open('x',encoding='utf-8') as stream:
            stream.write('post_test_development=true; SOFTWARE TESTS ONLY, NOT model-quality evidence\n');stream.flush()
            process=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-u',str(ROOT/'scripts/check_phase0_baseline.py'),
                '--regression','--frontend'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=False)
        update('AWAITING_EVIDENCE_REVIEW' if process.returncode==0 else 'REGRESSION_FAILED',
            regression_returncode=process.returncode,finished_utc=datetime.now(timezone.utc).isoformat())
        return process.returncode
    except Exception as exc:
        update('SUPERVISOR_FAILED',reason=str(exc));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True);parser.add_argument('--preflight',required=True)
    parser.add_argument('--dedicated-log',required=True)
    args=parser.parse_args();sys.exit(supervise(args.version,args.preflight,args.dedicated_log))

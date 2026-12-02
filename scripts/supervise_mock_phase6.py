"""Detached Phase6-only job: fresh fixed training, then existing software regression.

No retries, tuning, activation, TEST model-quality evaluation, or Phase7. The final
scientific report still requires review of the generated validation evidence.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.app.ai.mock_checkpoint_io import atomic_write


def supervise(version,restart_of,*,root=ROOT,recover_from=None):
    for value in (version,restart_of,*([recover_from] if recover_from is not None else [])):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}',value):
            raise ValueError('Safe exclusive research run versions required')
    if version in (restart_of,recover_from):raise ValueError('Fresh run cannot overwrite interrupted parent')
    if (root/'docs/training/development/mock_phase_6'/version).exists():
        raise FileExistsError('Fresh restart run already exists')
    control=root/'docs/training/development/mock_phase_6_jobs'/version
    control.mkdir(parents=True,exist_ok=False)
    state={'run_version':version,'restart_of':restart_of,'supervisor_pid':os.getpid(),
           'recover_from':recover_from,
           'started_utc':datetime.now(timezone.utc).isoformat(),
           'mock_only':True,'production_eligible':False,'test_quality_evaluated':False,'phase7_started':False,
           'automatic_retries':0,'report_status':'NOT COMPLETE; evidence review required after training and regression'}
    def update(stage,**extra):
        state.update(stage=stage,**extra)
        encoded=(json.dumps(state,indent=2)+'\n').encode('utf-8')
        atomic_write(control/'status.json',lambda stream:stream.write(encoded))
        print(json.dumps({'event':'PHASE6_JOB','stage':stage,**extra}),flush=True)
    try:
        update('TRAINING')
        training=[str(root/'.venv-gpu/Scripts/python.exe'),'-u',str(root/'scripts/run_mock_mvp_training.py'),
                  '--version',version,'--restart-of',restart_of]
        if recover_from is not None:training.extend(['--recover-from',recover_from])
        result=subprocess.run(training,cwd=root,check=False)
        if result.returncode:
            update('TRAINING_FAILED',training_returncode=result.returncode)
            return result.returncode
        update('SOFTWARE_REGRESSION',training_returncode=0)
        regression=[str(root/'.venv/Scripts/python.exe'),'-u',str(root/'scripts/check_phase0_baseline.py'),
                    '--regression','--frontend']
        result=subprocess.run(regression,cwd=root,check=False)
        update('AWAITING_EVIDENCE_REVIEW' if result.returncode==0 else 'REGRESSION_FAILED',
               regression_returncode=result.returncode,finished_utc=datetime.now(timezone.utc).isoformat())
        return result.returncode
    except Exception as exc:
        update('SUPERVISOR_FAILED',error=str(exc))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True)
    parser.add_argument('--restart-of',required=True)
    parser.add_argument('--recover-from')
    args=parser.parse_args()
    sys.exit(supervise(args.version,args.restart_of,recover_from=args.recover_from))

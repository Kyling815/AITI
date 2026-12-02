"""Two NEW seeds sequentially, then full historical regression. NO reruns/seed selection."""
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


def supervise(version,preflight,dedicated_log):
    if not re.fullmatch(r'[0-9]{8}_multiseed512(?:_rerun[1-9][0-9]*)?_v1',version):raise ValueError('Safe version required')
    directory=ROOT/'docs/training/development/mock_phase_10_jobs'/version;directory.mkdir(parents=True,exist_ok=False)
    state=dict(version=version,pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),seeds=[1337,2026],completed_seeds=[],
        seed42_rerun=False,automatic_retries=0,best_seed_selected=False,post_test_development=True,mock_only=True,
        production_eligible=False,test_evaluated=False,phase11_started=False)
    def update(stage,**fields):
        state.update(stage=stage,**fields);encoded=(json.dumps(state,indent=2)+'\n').encode()
        atomic_write(directory/'status.json',lambda stream:stream.write(encoded));print(json.dumps(state),flush=True)
    try:
        for seed in (1337,2026):
            update('TRAINING',current_seed=seed)
            with (directory/f'seed{seed}.log').open('x',encoding='utf-8') as stream:
                stream.write('post_test_development=true;512 REPLICATION ONLY;fresh seed;TRAIN/VAL only;NO TEST\n');stream.flush()
                result=subprocess.run([str(ROOT/'.venv-gpu/Scripts/python.exe'),'-u',str(ROOT/'scripts/run_mock_multiseed512.py'),
                    '--version',version,'--seed',str(seed),'--preflight',str(Path(preflight).resolve()),
                    '--dedicated-log',str(Path(dedicated_log).resolve())],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=False)
            if result.returncode:
                update('BLOCKED_BY_GPU_MEMORY' if result.returncode==75 else 'TRAINING_FAILED',training_returncode=result.returncode);return result.returncode
            state['completed_seeds'].append(seed)
        update('SOFTWARE_REGRESSION',current_seed=None)
        with (directory/'regression.log').open('x',encoding='utf-8') as stream:
            stream.write('post_test_development=true;old SOFTWARE contracts only;NO Phase10 weights/quality on TEST\n');stream.flush()
            result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-u',str(ROOT/'scripts/check_phase0_baseline.py'),
                '--regression','--frontend'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=False)
        update('AWAITING_EVIDENCE_REVIEW' if result.returncode==0 else 'REGRESSION_FAILED',regression_returncode=result.returncode,
            finished_utc=datetime.now(timezone.utc).isoformat());return result.returncode
    except Exception as exc:update('SUPERVISOR_FAILED',reason=str(exc));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--version',required=True)
    parser.add_argument('--preflight',required=True);parser.add_argument('--dedicated-log',required=True);args=parser.parse_args()
    sys.exit(supervise(args.version,args.preflight,args.dedicated_log))

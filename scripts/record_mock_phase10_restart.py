"""Document explicit user-requested restart, never infer an interruption cause or tune."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_mock_phase8 import sha
from scripts.mock_balanced_artifacts import json_new
from backend.app.ai.mock_multiseed512 import build_seeded
from backend.app.ai.mock_mvp_training import state_digest


def record(output,request):
    old=ROOT/'docs/training/development/mock_phase_10/20261021_multiseed512_v1'
    job=ROOT/'docs/training/development/mock_phase_10_jobs/20261021_multiseed512_v1'
    status=json.loads((job/'status.json').read_text(encoding='utf-8'))
    if status['stage']!='TRAINING_FAILED' or status['completed_seeds']:raise ValueError('Expected old interrupted, incomplete attempt')
    history=[json.loads(line) for line in (old/'seed1337/epochs.jsonl').read_text(encoding='utf-8').splitlines()]
    config=json.loads((old/'seed1337/run_config.json').read_text(encoding='utf-8'))
    model=build_seeded(1337);initial=state_digest(model)
    if initial!=config['initialization_control']['fresh_state_sha256']:raise ValueError('Fresh initialization changed from interrupted attempt')
    json_new(output,dict(created_utc=datetime.now(timezone.utc).isoformat(),reason='Explicit user request: rerun phase10',
        request_attachment_sha256=sha(request),previous_attempt=old.relative_to(ROOT).as_posix(),
        previous_status=status,completed_epochs_seed1337=history[-1]['epoch'],seed2026_started=False,
        observation='Log stops mid epoch28, no Python traceback or CUDA OOM record observed; exit code only, cause not inferred.',
        preserved=True,old_history_sha256=sha(old/'seed1337/epochs.jsonl'),old_log_sha256=sha(job/'seed1337.log'),
        fresh_seed1337_initial_state_matches_old_initial=True,fresh_state_sha256=initial,
        initialization_only_no_forward=True,restart_from_epoch0=True,resume_from_checkpoint=False,
        seed42_rerun=False,additional_independent_seed_count=0,partial_run_excluded_reason='Incomplete interrupted attempt; explicit restart request, not quality-based seed selection',
        learning_configuration_changed=False,metadata_only_changes=['Allow explicit rerun output version suffix','Protect old interrupted attempt in new snapshot','Report actual rerun test evidence']))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--request',required=True)
    args=parser.parse_args();record(args.output,args.request)

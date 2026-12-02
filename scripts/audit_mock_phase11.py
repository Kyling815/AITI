"""Protect all historical data/artifacts/environments; no TEST decoding."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_mock_phase8 import sha,environment,verify
from scripts.mock_balanced_artifacts import json_new


def capture(output):
    rows=[]
    for directory in ('Data','storage','docs/training'):
        for path in sorted((ROOT/directory).rglob('*')):
            relative=path.relative_to(ROOT).as_posix()
            if path.is_file() and not relative.startswith(('docs/training/development/mock_phase_11/','docs/training/mock_phase_11_')):
                rows.append(dict(path=relative,sha256=sha(path),bytes=path.stat().st_size))
    code=[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)) for folder in ('backend','scripts','tests') for p in sorted((ROOT/folder).rglob('*.py'))]
    json_new(output,dict(protected_files=rows,code_baseline=code,environments=environment(),
        audit_scope='All historical Data/storage/training evidence, INCLUDING Phase6–10 and old interrupted Phase10; only Phase11 owned outputs excluded. Raw hashes, no TEST decoding.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--capture',action='store_true');p.add_argument('--verify');p.add_argument('--output',required=True);a=p.parse_args()
    if a.capture:capture(a.output)
    elif a.verify:verify(a.verify,a.output)
    else:p.error('capture or verify required')

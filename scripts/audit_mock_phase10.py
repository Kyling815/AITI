"""Phase10 preservation snapshot; byte hashing only, never TEST decoding/inference."""
import argparse
import json
import re
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_mock_phase8 import sha,environment,verify
from scripts.mock_balanced_artifacts import json_new


def capture(output,version=None):
    if version is not None and not re.fullmatch(r'[0-9]{8}_multiseed512(?:_rerun[1-9][0-9]*)?_v1',version):
        raise ValueError('Safe explicitly scoped version required')
    excluded=tuple(f'docs/training/development/{folder}/{version}/' for folder in ('mock_phase_10','mock_phase_10_jobs'))
    excluded+=(f'docs/training/development/mock_phase_10_audit/{version}_',)
    rows=[]
    for folder in ('Data','storage','docs/training'):
        for path in sorted((ROOT/folder).rglob('*')):
            relative=path.relative_to(ROOT).as_posix()
            owned=relative.startswith(excluded) if version is not None else ('/mock_phase_10' in relative or relative.startswith('docs/training/mock_phase_10'))
            if path.is_file() and not owned:
                rows.append(dict(path=relative,sha256=sha(path),bytes=path.stat().st_size))
    code=[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)) for folder in ('backend','scripts','tests')
        for p in sorted((ROOT/folder).rglob('*.py'))]
    json_new(output,dict(protected_files=rows,code_baseline=code,environments=environment(),
        audit_scope='All existing Data/storage/training evidence INCLUDING Phase6-9/seed42 and old interrupted Phase10 when version-scoped; no TEST decoding. Only current owned outputs excluded.',
        owned_version=version))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--capture',action='store_true');parser.add_argument('--verify')
    parser.add_argument('--version');parser.add_argument('--output',required=True);args=parser.parse_args();Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    if args.capture:capture(args.output,args.version)
    elif args.verify:verify(args.verify,args.output)
    else:parser.error('capture or verify required')

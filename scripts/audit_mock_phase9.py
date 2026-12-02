"""Phase9 protection audit: post_test_development=true; raw-byte checks only."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_mock_phase8 import sha,environment
from scripts.mock_balanced_artifacts import json_new


def capture(output):
    rows=[]
    for name in ('Data','storage','docs/training'):
        for path in sorted((ROOT/name).rglob('*')):
            relative=path.relative_to(ROOT).as_posix()
            if path.is_file() and '/mock_phase_9' not in relative and not relative.startswith('docs/training/mock_phase_9'):
                rows.append(dict(path=relative,sha256=sha(path),bytes=path.stat().st_size))
    code=[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)) for folder in ('backend','scripts','tests')
          for p in sorted((ROOT/folder).rglob('*.py'))]
    json_new(output,dict(protected_files=rows,code_baseline=code,environments=environment(),
        scope='All preexisting Data/storage/training evidence including frozen Phase6/7/8; byte hashes only, no TEST image decoding/model inference'))


def verify(baseline,output):
    original=json.loads(Path(baseline).read_text(encoding='utf-8'))
    changed=[x['path'] for x in original['protected_files'] if not (ROOT/x['path']).is_file() or sha(ROOT/x['path'])!=x['sha256']]
    code=[x['path'] for x in original['code_baseline'] if not (ROOT/x['path']).is_file() or sha(ROOT/x['path'])!=x['sha256']]
    same=original['environments']==environment();checks={}
    for name in ('.venv','.venv-gpu','.venv-tensorrt'):
        p=subprocess.run([str(ROOT/name/'Scripts/python.exe'),'-m','pip','check'],capture_output=True,text=True)
        checks[name]=dict(returncode=p.returncode,stdout=p.stdout.strip(),stderr=p.stderr.strip())
    registry=json.loads((ROOT/'storage/metadata/fabric_registry.json').read_text(encoding='utf-8'))
    references={k:{field:registry['fabrics'][k][field] for field in ('status','active_reference')} for k in ('fabric_001','fabric_002')}
    result=dict(protected_count=len(original['protected_files']),preexisting_python_count=len(original['code_baseline']),
        changed_protected_files=changed,changed_preexisting_code=code,environments_unchanged=same,pip_checks=checks,
        fabric_references=references,passed=not changed and not code and same and all(v['returncode']==0 for v in checks.values())
            and all(v['status']=='INACTIVE' and v['active_reference'] is None for v in references.values()))
    json_new(output,result)
    if not result['passed']:raise ValueError('Phase9 integrity failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--capture',action='store_true')
    parser.add_argument('--verify');parser.add_argument('--output',required=True)
    args=parser.parse_args();Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    if args.capture:capture(args.output)
    elif args.verify:verify(args.verify,args.output)
    else:parser.error('capture or verify required')

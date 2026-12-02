"""Read-only protection audit except NEW audit JSON outputs; post_test_development=true."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.mock_balanced_artifacts import json_new


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def environment():
    code="import importlib.metadata as m,json; print(json.dumps({d.metadata['Name'].lower():{'version':d.version,'record':d.read_text('RECORD')} for d in m.distributions()},sort_keys=True))"
    result={}
    for name in ('.venv','.venv-gpu','.venv-tensorrt'):
        process=subprocess.run([str(ROOT/name/'Scripts/python.exe'),'-c',code],check=True,capture_output=True,text=True)
        rows=json.loads(process.stdout)
        result[name]=dict(distributions={k:v['version'] for k,v in rows.items()},
            distribution_record_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
    return result


def capture(path):
    protected=[]
    for directory in ('Data','storage','docs/training'):
        for item in (ROOT/directory).rglob('*'):
            relative=item.relative_to(ROOT).as_posix()
            if item.is_file() and '/mock_phase_8' not in relative and not relative.startswith('docs/training/mock_phase_8'):
                protected.append(dict(path=relative,sha256=sha(item),bytes=item.stat().st_size))
    code=[]
    for directory in ('backend','scripts','tests'):
        for item in (ROOT/directory).rglob('*.py'):
            code.append(dict(path=item.relative_to(ROOT).as_posix(),sha256=sha(item)))
    json_new(path,dict(protected_files=protected,code_baseline=code,environments=environment(),
        audit_scope='Raw-byte integrity hashes only; no canonical TEST image decoding/model inference; all old artifacts immutable'))


def verify(baseline,output):
    original=json.loads(Path(baseline).read_text(encoding='utf-8'))
    changed=[row['path'] for row in original['protected_files'] if not (ROOT/row['path']).is_file() or sha(ROOT/row['path'])!=row['sha256']]
    code_changed=[row['path'] for row in original['code_baseline'] if not (ROOT/row['path']).is_file() or sha(ROOT/row['path'])!=row['sha256']]
    environment_equal=original['environments']==environment()
    registry=json.loads((ROOT/'storage/metadata/fabric_registry.json').read_text(encoding='utf-8'))
    refs={key:dict(status=registry['fabrics'][key]['status'],active_reference=registry['fabrics'][key]['active_reference']) for key in ('fabric_001','fabric_002')}
    checks={}
    for name in ('.venv','.venv-gpu','.venv-tensorrt'):
        process=subprocess.run([str(ROOT/name/'Scripts/python.exe'),'-m','pip','check'],capture_output=True,text=True)
        checks[name]=dict(returncode=process.returncode,stdout=process.stdout.strip(),stderr=process.stderr.strip())
    result=dict(changed_protected_files=changed,changed_preexisting_code=code_changed,
        protected_count=len(original['protected_files']),preexisting_python_count=len(original['code_baseline']),
        environments_unchanged=environment_equal,pip_checks=checks,fabric_references=refs,
        passed=not changed and not code_changed and environment_equal and all(x['returncode']==0 for x in checks.values())
            and all(x['status']=='INACTIVE' and x['active_reference'] is None for x in refs.values()))
    json_new(output,result)
    if not result['passed']:raise ValueError('Phase8 closure integrity failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture');parser.add_argument('--verify');parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if args.capture:capture(args.output)
    elif args.verify:verify(args.verify,args.output)
    else:parser.error('capture or verify required')

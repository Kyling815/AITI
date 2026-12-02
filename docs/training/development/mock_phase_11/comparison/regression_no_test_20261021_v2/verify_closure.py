"""Guarded synthetic runtime smoke and restricted integrity; never hash TEST payloads."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(ROOT))
from scripts.audit_mock_phase8 import environment


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def new_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def main():
    if os.environ.get('PHASE11_NO_TEST_POLICY') != str(HERE / 'policy.json'):
        raise RuntimeError('Must run with the regression guard enabled through sitecustomize')
    from no_test_guard import forbidden
    with (HERE / 'runtime_smoke.log').open('x', encoding='utf-8') as log:
        smoke = subprocess.run([sys.executable, 'scripts/check_phase0_baseline.py', '--frontend'],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if smoke.returncode:
        raise RuntimeError('Synthetic runtime smoke failed; preserve log and STOP')
    policy = json.loads((HERE / 'policy.json').read_text(encoding='utf-8'))
    original = json.loads((ROOT / policy['preflight_path']).read_text(encoding='utf-8'))
    mock = ROOT / 'Data/Mock_Data'
    split = json.loads((mock / 'metadata/mock_split_v1.json').read_text(encoding='utf-8'))
    with (mock / 'metadata/mock_supervised_manifest_v1.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    allowed = {os.path.normcase(str((mock / row[key]).resolve()))
               for row in rows if split['assignments'][row['sample_id']] in ('train', 'validation')
               for key in ('image_path', 'mask_path', 'source_image_path') if row[key]}
    checked, omitted, changed = [], [], []
    for row in original['protected_files']:
        path = ROOT / row['path']
        # Metadata/stat only until the path has been explicitly authorized.
        if forbidden(path):
            omitted.append(dict(path=row['path'], reason='CANONICAL_TEST_PAYLOAD_OR_KNOWN_IMAGE_ALIAS: no read/hash'))
            continue
        if row['path'].startswith('Data/') and os.path.normcase(str(path.resolve())) not in allowed:
            if not row['path'].startswith('Data/Mock_Data/metadata/'):
                omitted.append(dict(path=row['path'], reason='OTHER_DATA_OUTSIDE_TRAIN_VAL_PAYLOAD_SCOPE: no read/hash'))
                continue
        checked.append(row['path'])
        if not path.is_file() or sha(path) != row['sha256']:
            changed.append(row['path'])
    code_changed = [row['path'] for row in original['code_baseline']
                    if not (ROOT / row['path']).is_file() or sha(ROOT / row['path']) != row['sha256']]
    frozen = json.loads((HERE / 'original_evidence/artifact_manifest_sha256.json').read_text(encoding='utf-8'))
    dev = HERE.parents[1]
    benchmark_changed = [row['path'] for row in frozen['files']
                         if not (dev / row['path']).is_file() or sha(dev / row['path']) != row['sha256']]
    snapshots_changed = [row['snapshot'] for row in policy['original_evidence_copies']
                         if sha(ROOT / row['snapshot']) != row['sha256']]
    env_equal = environment() == original['environments']
    checks = {}
    for name in ('.venv', '.venv-gpu', '.venv-tensorrt'):
        process = subprocess.run([str(ROOT / name / 'Scripts/python.exe'), '-m', 'pip', 'check'],
                                 capture_output=True, text=True)
        checks[name] = dict(returncode=process.returncode, stdout=process.stdout.strip(), stderr=process.stderr.strip())
    registry = json.loads((ROOT / 'storage/metadata/fabric_registry.json').read_text(encoding='utf-8'))
    refs = {key: {field: registry['fabrics'][key][field] for field in ('status', 'active_reference')}
            for key in ('fabric_001', 'fabric_002')}
    passed = (not changed and not code_changed and not benchmark_changed and not snapshots_changed and env_equal
              and all(item['returncode'] == 0 for item in checks.values())
              and all(item['status'] == 'INACTIVE' and item['active_reference'] is None for item in refs.values()))
    result = dict(generated_utc=datetime.now(timezone.utc).isoformat(), passed=passed,
                  scope='Restricted rehash only; forbidden TEST and other out-of-scope data payloads NOT rehashed. Historical whole-data integrity remains historical evidence, not a fresh all-data verification.',
                  original_protected_count=len(original['protected_files']), checked_count=len(checked),
                  checked_paths=checked, omitted_count=len(omitted), omitted=omitted,
                  changed_protected_files=changed, preexisting_python_count=len(original['code_baseline']),
                  changed_preexisting_code=code_changed, frozen_phase11_files_checked=len(frozen['files']),
                  changed_frozen_phase11_files=benchmark_changed, changed_original_snapshots=snapshots_changed,
                  environments_unchanged=env_equal, pip_checks=checks, fabric_references=refs,
                  frontend_synthetic_runtime_smoke_pass=True, runtime_smoke_log_sha256=sha(HERE / 'runtime_smoke.log'))
    new_json(HERE / 'restricted_integrity.json', result)
    print(json.dumps({k: result[k] for k in ('passed', 'checked_count', 'omitted_count', 'preexisting_python_count', 'frozen_phase11_files_checked', 'environments_unchanged', 'fabric_references')}), flush=True)
    if not passed:
        raise RuntimeError('Restricted integrity failed')


if __name__ == '__main__':
    main()

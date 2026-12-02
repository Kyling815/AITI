"""New supplemental manifest; preserve the original benchmark manifest/artifacts."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEV = HERE.parents[1]
ROOT = HERE.parents[5]


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    base = ROOT / 'docs/training/mock_phase_11_research_benchmark_report'
    old = json.loads((HERE/'original_evidence'/base.with_suffix('.json').name).read_text(encoding='utf-8'))
    current = json.loads(base.with_suffix('.json').read_text(encoding='utf-8'))
    allowed_changes = {'status', 'software_verification', 'software_regression_closure'}
    changed = sorted(k for k in old.keys() | current.keys() if old.get(k) != current.get(k))
    assert set(changed) <= allowed_changes, changed
    assert current['software_regression_closure']['status'] == 'PASS WITH EXPLICIT POLICY SKIPS'
    original = json.loads((HERE/'original_evidence/artifact_manifest_sha256.json').read_text(encoding='utf-8'))
    assert sha(DEV/'artifact_manifest_sha256.json') == sha(HERE/'original_evidence/artifact_manifest_sha256.json')
    assert all(sha(DEV/row['path']) == row['sha256'] for row in original['files'])
    closure = json.loads((HERE/'closure.json').read_text(encoding='utf-8'))
    assert current['software_regression_closure']['counts'] == closure['counts']
    assert current['software_regression_closure']['collected'] == closure['collected']
    assert current['software_regression_closure']['phase12_started'] is False
    text = base.with_suffix('.md').read_text(encoding='utf-8')
    original_text = (HERE/'original_evidence'/base.with_suffix('.md').name).read_text(encoding='utf-8')
    assert text.split('## 2.', 1)[1].split('## 11.', 1)[0] == original_text.split('## 2.', 1)[1].split('## 11.', 1)[0], 'Research definitions/results/tables must remain byte-equivalent'
    passed_vi = format(closure['counts']['PASSED'], ',').replace(',', '.')
    assert passed_vi in text and str(closure['counts']['SKIPPED']) in text
    assert 'NOT RUN pending policy' not in text and 'CHƯA CHẠY' not in text
    assert 'Canonical TEST đã consumed từ Phase7' in text
    target = DEV/'artifact_manifest_no_test_regression_v2.json'
    assert not target.exists(), 'Do not overwrite a finalized revision'
    files = [dict(path=f.relative_to(DEV).as_posix(), sha256=sha(f), bytes=f.stat().st_size)
             for f in sorted(DEV.rglob('*')) if f.is_file() and '__pycache__' not in f.parts]
    result = dict(generated_utc=datetime.now(timezone.utc).isoformat(),
                  revision='Phase11 strict-NO-TEST software regression closure v2; failed v1 attempt retained',
                  scope='Current report hashes and all Phase11 artifact files except this manifest and transient __pycache__. Original benchmark manifest retained unchanged; its report hashes describe the original snapshots, not the amended reports.',
                  original_manifest='artifact_manifest_sha256.json',
                  original_report_snapshot_directory=(HERE/'original_evidence').relative_to(DEV).as_posix(),
                  original_benchmark_files_unchanged=len(original['files']),
                  changed_report_json_keys=changed, research_quality_values_unchanged=True,
                  phase12_started=False, files=files,
                  report_md_sha256=sha(base.with_suffix('.md')),
                  report_json_sha256=sha(base.with_suffix('.json')))
    with target.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    # Verification reads only owned report/artifact files, never Data payloads.
    assert all(sha(DEV/row['path']) == row['sha256'] for row in files)
    print(json.dumps(dict(manifest=str(target.relative_to(ROOT)), files=len(files),
                          original_benchmark_files_unchanged=len(original['files']),
                          research_quality_values_unchanged=True, changed_report_json_keys=changed)), flush=True)


if __name__ == '__main__':
    main()

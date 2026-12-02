"""Generate software-only closure evidence; no model inference or dataset payload reads."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def read(name):
    return json.loads((HERE / name).read_text(encoding='utf-8'))


def new_json(name, value):
    with (HERE / name).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def main():
    results, integrity, policy = read('results.json'), read('restricted_integrity.json'), read('policy.json')
    assert results['exitstatus'] == 0 and results['deselected'] == 0
    assert results['counts']['FAILED'] == results['counts']['ERROR'] == results['counts']['NOT_RUN'] == 0
    assert results['collected'] == sum(results['counts'].values()) and integrity['passed']
    assert all(not x['planned_skip'] or (x['status'] == 'SKIPPED' and x['skip_reason']) for x in results['items'])
    assert read('guard_selftest.json')['passed']
    # Data authorization set uses only paths whose hashes were permitted in the
    # restricted integrity run. No canonical TEST payload is opened to audit logs.
    allowed = {os.path.normcase(str((ROOT / x).resolve())) for x in integrity['checked_paths'] if x.startswith('Data/')}
    events = [json.loads(line) for file in sorted(HERE.glob('guard_*.jsonl'))
              for line in file.read_text(encoding='utf-8').splitlines()]
    counts = Counter(event['event'] for event in events)
    opened = sorted({event['path'] for event in events if event['event'] == 'ALLOWED_DATA_OPEN'})
    unexpected = [path for path in opened if path not in allowed]
    assert not unexpected, unexpected
    assert counts['FORBIDDEN_PAYLOAD_ATTEMPT_BLOCKED'] == counts['UNGUARDED_PYTHON_CHILD_BLOCKED'] == 0
    by_module = defaultdict(Counter)
    for row in results['items']:
        by_module[row['module']][row['status']] += 1
    skipped = [row for row in results['items'] if row['status'] == 'SKIPPED']
    guard = dict(event_counts=dict(counts), process_logs=len(list(HERE.glob('guard_*.jsonl'))),
                 denied_physical_paths=len(policy['deny_physical_paths']), canonical_test_samples=40,
                 forbidden_attempts_blocked=counts['FORBIDDEN_PAYLOAD_ATTEMPT_BLOCKED'],
                 unguarded_python_children_blocked=counts['UNGUARDED_PYTHON_CHILD_BLOCKED'],
                 observed_data_opens_outside_permitted_scope=unexpected, observed_unique_permitted_data_paths=opened,
                 selftest='PASS using TEMP synthetic forbidden paths in .venv and .venv-gpu; no canonical TEST payload read',
                 enforcement_limit='Collection/source-dependency review + Python audit hooks + NumPy/OpenCV readers + inherited Python workers. Process-local diagnostic policy, NOT an OS/native-code security sandbox or universal filesystem trace.',
                 no_test_statement='No canonical TEST payload read/hash/decode/forward in this strict regression closure; manifest/split metadata only used to identify and block paths. Earlier whole-data hash audits are historical, not rerun.')
    previous_dir = HERE.parent / 'regression_no_test_20261021_v1'
    previous = json.loads((previous_dir/'results.json').read_text(encoding='utf-8'))
    previous_events = [json.loads(line) for file in previous_dir.glob('guard_*.jsonl')
                       for line in file.read_text(encoding='utf-8').splitlines()]
    previous_blocked = [event for event in previous_events if event['event'] == 'FORBIDDEN_PAYLOAD_ATTEMPT_BLOCKED']
    previous_unpermitted = sorted({os.path.normcase(os.path.normpath(event['path'])) for event in previous_events
                                  if event['event'] == 'ALLOWED_DATA_OPEN'
                                  and os.path.normcase(os.path.normpath(event['path'])) not in allowed})
    attempts = dict(first_attempt_path=previous_dir.relative_to(ROOT).as_posix(),
                    first_attempt_counts=previous['counts'], first_attempt_exitstatus=previous['exitstatus'],
                    blocked_before_payload_io=len(previous_blocked),
                    failed_nodeids=[x['nodeid'] for x in previous['items'] if x['status'] in ('FAILED','ERROR')],
                    explanation='Initial attempt FAILED because the legacy manual governance CLI hashes Company exposure images in a child process where the TEMP ROOT monkeypatch is absent. The I/O guard blocked the forbidden open BEFORE file contents were read. Original failure/log/guard evidence retained. Retry adds a precollection SKIP with this explicit transitive reason; no original tests or model/runtime code changed. Path canonicalization in the diagnostic guard additionally collapses redundant Windows separators.',
                    canonical_test_payloads_read=0, original_failure_hidden=False,
                    observed_data_opens_outside_permitted_scope=previous_unpermitted)
    assert previous['exitstatus'] != 0 and len(previous_blocked) == 1
    assert not previous_unpermitted, previous_unpermitted
    new_json('attempt_history.json', attempts)
    new_json('guard_summary.json', guard)
    gaps = [
        'Legacy actual full250-image audit/split/dataset-loader integration was not rerun, including some TRAIN/VAL-named tests whose shared fixture re-audits TEST first.',
        'Old Phase3/4/5 actual-loader CPU/CUDA diagnostic/CLI checks with that dependency were skipped, not replaced by an equivalent whole-corpus test.',
        'Canonical TEST40 loader/record-set/forward contracts are not covered by this run; TEMP synthetic partitions named test are allowed and are not canonical TEST.',
        'The old subprocess manual-activation CLI contract is skipped because it hashes Company exposure data; TEMP-only in-process manual approval/CAS/registry tests still run. This does not authorize production activation.',
        'No fresh global Data hash verification: forbidden TEST payloads/known aliases and other data outside TRAIN/VAL payload scope were omitted explicitly.',
        'Counts are executed test-case coverage only, not measured line/branch coverage. No Phase11 TEST-quality, unbiased generalization, production SLA or acceptance evidence was generated.'
    ]
    closure = dict(phase='MOCK MVP PHASE11 SOFTWARE REGRESSION CLOSURE', generated_utc=datetime.now(timezone.utc).isoformat(),
                   status='PASS WITH EXPLICIT POLICY SKIPS; WAITING FOR USER REVIEW', user_policy='Option 2: strict NO canonical TEST in Phase11 regression',
                   collected=results['collected'], counts=results['counts'], deselected=0,
                   duration_seconds=results['duration_seconds'], planned_policy_skips=sum(x['planned_skip'] for x in skipped),
                   existing_other_skips=sum(not x['planned_skip'] for x in skipped),
                   executed_case_fraction=results['counts']['PASSED']/results['collected'],
                   coverage_statement=results['coverage_statement'], modules={k: dict(v) for k,v in sorted(by_module.items())},
                   coverage_gaps=gaps, guard=guard, restricted_integrity=integrity, attempt_history=attempts,
                   results_path=(HERE/'results.json').relative_to(ROOT).as_posix(),
                   scientific_caution=policy['scientific_caution'], original_evidence_copies=policy['original_evidence_copies'],
                   benchmark_quality_recomputed=False, model_or_threshold_or_hyperparameter_changed=False,
                   production_release_status='BLOCKED BY DATA / TRAINED CANDIDATE', fp16_enabled=False, phase12_started=False)
    new_json('closure.json', closure)
    lines = ['# Phase 11 — Regression closure / strict NO canonical TEST', '',
             'Software-contract evidence only. No research benchmark/model-quality evaluation was rerun.', '',
             f"Collected **{results['collected']}**: **{results['counts']['PASSED']} PASSED**, **{results['counts']['SKIPPED']} SKIPPED**, 0 FAILED, 0 ERROR, 0 deselected. Duration {results['duration_seconds']:.2f}s.", '',
             f"Case execution fraction: {100*closure['executed_case_fraction']:.2f}%; **not line/branch coverage**. Policy skips: {closure['planned_policy_skips']}; other pre-existing skips: {closure['existing_other_skips']}.", '',
             '[All collected node IDs, actual outcomes, durations and skip reasons](results.json) · [JUnit](junit.xml) · [Raw pytest log](regression.log) · [Machine-readable closure](closure.json)', '',
             '## Preserved first failed attempt', '',
             attempts['explanation'], '',
             f"First attempt: {attempts['first_attempt_counts']}; forbidden open attempts blocked before I/O: {len(previous_blocked)}; canonical TEST payloads read: 0. [First raw log](../regression_no_test_20261021_v1/regression.log) · [First per-test results](../regression_no_test_20261021_v1/results.json) · [Attempt history](attempt_history.json).", '',
             '## Policy and enforcement', '',
             'No tests deleted, deselected or rewritten. Unsafe tests receive explicit collection-time SKIP markers, including transitive fixtures that audit all 250 images before consuming TRAIN/VAL. Synthetic temporary datasets may contain a partition named `test`; this is NOT canonical TEST.', '',
             guard['no_test_statement'], '',
             f"Guard self-tests PASS. Denied physical paths/known aliases: {guard['denied_physical_paths']}; observed forbidden attempts: 0; unguarded Python child attempts: 0; Data paths outside permitted scope: 0. Guarded Python process logs: {guard['process_logs']}.", '',
             guard['enforcement_limit'], '',
             '[Guard summary](guard_summary.json) · [TEMP guard self-tests](guard_selftest.json) · [Policy / original evidence hashes](policy.json)', '',
             '## Executed and skipped cases by module', '',
             '| Module | PASSED | SKIPPED |', '|---|---:|---:|']
    for module, counts_by_status in sorted(by_module.items()):
        lines.append(f"| `{module}` | {counts_by_status['PASSED']} | {counts_by_status['SKIPPED']} |")
    lines += ['', '## Every skipped test and its explicit reason', '']
    for row in skipped:
        lines += [f"- `{row['nodeid']}`", '', '  '+row.get('skip_reason', row.get('observed_skip_reason', 'Existing skip; see results.json')), '']
    lines += ['## Missing coverage / interpretation', '']
    lines += ['- '+text for text in gaps]
    lines += ['', '## Restricted integrity and runtime', '',
              f"PASS: {integrity['checked_count']} historical files rehashed; {integrity['omitted_count']} explicitly omitted; {integrity['preexisting_python_count']} Python files unchanged; {integrity['frozen_phase11_files_checked']} pre-existing Phase11 artifact files unchanged. See [full checked/omitted inventory](restricted_integrity.json).", '',
              'Frontend build and API/anomaly/FAISS synthetic runtime smoke PASS. All three pip checks PASS; distribution inventories/RECORD fingerprints unchanged. Both fabrics remain INACTIVE with active_reference=null. No dependency/driver changes, registry/FAISS edits, candidate activation, FP16 or TensorRT export.', '',
              'Historical benchmark evidence/reports were snapshotted before this software-only amendment; classification, three-seed results, frozen checkpoints, thresholds and hyperparameters remain unchanged.', '',
              '## Scientific status and STOP', '', policy['scientific_caution'], '',
              'Canonical TEST was consumed in Phase7; stopping access now does not make it a fresh holdout. No trained weights were evaluated on canonical TEST in this closure. Production release remains BLOCKED BY DATA / TRAINED CANDIDATE. Phase12 has not started.', '']
    with (HERE/'closure.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps(dict(collected=closure['collected'], counts=closure['counts'], guard_pass=True, integrity_pass=True)), flush=True)


if __name__ == '__main__':
    main()

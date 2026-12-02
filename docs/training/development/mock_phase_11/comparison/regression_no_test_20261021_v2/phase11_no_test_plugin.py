"""Collection-time SKIP with explicit transitive reasons; no deselection/rewrites."""
import inspect
import json
import os
from pathlib import Path
import re
import time
import pytest
from no_test_guard import install,log
install()
HERE=Path(__file__).resolve().parent
_rows={};_start=time.perf_counter()


def reason(function):
    try:source=inspect.getsource(function)
    except (TypeError,OSError):return None
    live=('Data/Mock_Data' in source or ('ROOT' in source and "'Data'" in source))
    if live and re.search(r'\bMockDatasetSource\s*\(',source):
        return 'Legacy MockDatasetSource calls verify_existing -> full250-image re-audit including canonical TEST payloads, even for TRAIN/VAL-only consumers.'
    if live and ('audit_mock(' in source or 'prepare_split(' in source):
        return 'Repository-wide dataset audit/split preparation scans canonical TEST images/masks/hashes; no re-audit/resplit permitted.'
    if 'physical_data_files(ROOT' in source or 'report = audit(ROOT)' in source:
        return 'Whole-repository data audit reads all Data payloads, including canonical TEST; also outside permitted synthetic/TRAIN/VAL regression scope.'
    for token in ('check_mock_model_baseline.py','mock_model_cuda_suite.py','check_mock_training_loop.py'):
        if token in source:return f'Default-root subprocess {token} constructs legacy full-corpus MockDatasetSource; indirectly touches canonical TEST before its smoke forward.'
    if 'audit_training_data.py' in source:
        return 'Default-root audit_training_data.py subprocess scans all Data, including canonical TEST payloads.'
    if 'check_phase18_release.py' in source and '--manual-activation-request' in source:
        return 'Manual governance CLI subprocess restores the real release_governance.ROOT (the TEMP fixture monkeypatch does not propagate); legacy_exposure_tokens hashes Company images including canonical TEST before checking the TEMP-only activation bundle.'
    if 'FrozenMockTestSource(ROOT/' in source:
        return 'Canonical TEST40 source/record-set contract itself is excluded by strict Phase11 policy, although this historical test normally only inspects metadata.'
    return None


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(session,config,items):
    for item in items:
        why=reason(item.obj);dependency=None
        if why is None:
            for name,definitions in item._fixtureinfo.name2fixturedefs.items():
                if name not in item.fixturenames:continue
                for definition in definitions:
                    why=reason(definition.func)
                    if why:dependency=f'{definition.func.__module__}.{definition.func.__name__}';break
                if why:break
        if why:
            message='PHASE11 STRICT NO CANONICAL TEST — '+why
            if dependency:message+=' Transitive fixture: '+dependency
            item.add_marker(pytest.mark.skip(reason=message))
        _rows[item.nodeid]=dict(nodeid=item.nodeid,module=item.nodeid.split('::')[0],planned_skip=why is not None,
            skip_reason=message if why else None,fixture_dependency=dependency,status='NOT_RUN',duration_seconds=0.)
    with (HERE/'collection.json').open('w',encoding='utf-8') as f:json.dump(dict(collected=len(items),deselected=0,planned_skips=sum(r['planned_skip'] for r in _rows.values()),items=list(_rows.values())),f,indent=2,ensure_ascii=False)
    log('COLLECTION_POLICY_APPLIED',collected=len(items),planned_skips=sum(r['planned_skip'] for r in _rows.values()),deselected=0)


def pytest_runtest_logreport(report):
    row=_rows[report.nodeid];row['duration_seconds']+=report.duration
    if report.skipped:
        row['status']='SKIPPED';row['observed_skip_reason']=str(report.longrepr)
    elif report.failed:
        row['status']='FAILED' if report.when=='call' else 'ERROR';row['failure']=str(report.longrepr)
    elif report.when=='call':row['status']='PASSED'


def pytest_sessionfinish(session,exitstatus):
    counts={key:sum(row['status']==key for row in _rows.values()) for key in ('PASSED','SKIPPED','FAILED','ERROR','NOT_RUN')}
    payload=dict(exitstatus=int(exitstatus),duration_seconds=time.perf_counter()-_start,counts=counts,collected=len(_rows),deselected=0,
        coverage_statement='Test-case execution counts only, NOT line/branch coverage or model-quality evidence.',items=list(_rows.values()))
    name='collection_dry_run.json' if session.config.option.collectonly else 'results.json'
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(payload,f,indent=2,ensure_ascii=False);f.write('\n')

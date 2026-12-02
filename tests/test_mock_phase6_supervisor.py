"""Only mocked job lifecycle; never launch training/regression from these fixtures."""
import json
from subprocess import CompletedProcess
from unittest.mock import Mock
import pytest
from scripts import supervise_mock_phase6 as supervisor


@pytest.mark.parametrize('codes,stage,calls',[
    ([0,0],'AWAITING_EVIDENCE_REVIEW',2),
    ([1],'TRAINING_FAILED',1),
    ([0,1],'REGRESSION_FAILED',2),
])
def test_fixed_training_then_regression_no_retries(tmp_path,monkeypatch,codes,stage,calls):
    run=Mock(side_effect=[CompletedProcess([],code) for code in codes]);monkeypatch.setattr(supervisor.subprocess,'run',run)
    result=supervisor.supervise('software_fixture_new','software_fixture_old',root=tmp_path)
    state=json.loads((tmp_path/'docs/training/development/mock_phase_6_jobs/software_fixture_new/status.json').read_text())
    assert state['stage']==stage and state['automatic_retries']==0 and not state['phase7_started']
    assert result==codes[-1] and run.call_count==calls
    first=run.call_args_list[0].args[0]
    assert '--restart-of' in first and '--resume' not in first
    if calls==2:assert run.call_args_list[1].args[0][-2:]==['--regression','--frontend']


def test_existing_run_and_unsafe_versions_cannot_be_restarted(tmp_path):
    with pytest.raises(ValueError):supervisor.supervise('../escape','old',root=tmp_path)
    with pytest.raises(ValueError):supervisor.supervise('same','same',root=tmp_path)
    (tmp_path/'docs/training/development/mock_phase_6/existing').mkdir(parents=True)
    with pytest.raises(FileExistsError):supervisor.supervise('existing','old',root=tmp_path)


def test_explicit_recovery_only_passed_to_training(tmp_path,monkeypatch):
    run=Mock(side_effect=[CompletedProcess([],0),CompletedProcess([],0)])
    monkeypatch.setattr(supervisor.subprocess,'run',run)
    assert supervisor.supervise('new','original',root=tmp_path,recover_from='failed_parent')==0
    assert run.call_args_list[0].args[0][-2:]==['--recover-from','failed_parent']
    assert '--recover-from' not in run.call_args_list[1].args[0]

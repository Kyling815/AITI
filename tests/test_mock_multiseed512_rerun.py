"""Rerun names affect only scoped output metadata, never learning configuration."""
import pytest
from scripts import run_mock_multiseed512 as runner


def test_explicit_rerun_version_is_new_scoped_directory(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'DEV',tmp_path/'mock_phase_10')
    output=runner.new_directory('20261021_multiseed512_rerun1_v1',1337)
    assert output==tmp_path/'mock_phase_10/20261021_multiseed512_rerun1_v1/seed1337'
    with pytest.raises(FileExistsError):runner.new_directory('20261021_multiseed512_rerun1_v1',1337)
    assert runner.frozen_contract(1337)['seed']==1337


@pytest.mark.parametrize('version',['../escape','20261021_multiseed512_rerun0_v1','20261021_multiseed512_rerun1_v1/../old'])
def test_rerun_rejects_escape_or_ambiguous_version(version):
    with pytest.raises(ValueError):runner.new_directory(version,1337)

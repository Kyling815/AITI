"""Temporary I/O fixtures only, never change ACL/driver/data or retry training."""
import os
from unittest.mock import Mock
import threading
import pytest
from backend.app.ai import mock_checkpoint_io as io


def locked():
    error=PermissionError('simulated Windows file sharing/access lock')
    error.winerror=5
    return error


def test_transient_windows_lock_retries_only_atomic_replace(tmp_path,monkeypatch):
    path=tmp_path/'checkpoint.pt';path.write_bytes(b'old')
    original=os.replace
    replace=Mock(side_effect=[locked(),locked(),None])
    def attempt(source,target):
        result=replace(source,target)
        if replace.call_count==3:original(source,target)
        return result
    monkeypatch.setattr(io.os,'replace',attempt);sleep=Mock();monkeypatch.setattr(io.time,'sleep',sleep)
    io.atomic_write(path,lambda stream:stream.write(b'new'))
    assert path.read_bytes()==b'new' and replace.call_count==3 and sleep.call_count==2


def test_persistent_windows_lock_fails_closed_retains_previous(tmp_path,monkeypatch):
    path=tmp_path/'checkpoint.pt';path.write_bytes(b'old')
    replace=Mock(side_effect=locked());monkeypatch.setattr(io.os,'replace',replace)
    monkeypatch.setattr(io.time,'sleep',Mock())
    with pytest.raises(PermissionError):io.atomic_write(path,lambda stream:stream.write(b'new'))
    assert path.read_bytes()==b'old' and replace.call_count==len(io.RETRY_DELAYS)+1


def test_plain_permission_denial_not_retried(tmp_path,monkeypatch):
    replace=Mock(side_effect=PermissionError('not a Windows sharing error'))
    monkeypatch.setattr(io.os,'replace',replace);sleep=Mock();monkeypatch.setattr(io.time,'sleep',sleep)
    with pytest.raises(PermissionError):io.atomic_write(tmp_path/'fixture.pt',lambda stream:stream.write(b'new'))
    assert replace.call_count==1;sleep.assert_not_called()


def test_unique_temps_tolerate_abandoned_previous_writer(tmp_path):
    path=tmp_path/'checkpoint.pt';(tmp_path/'checkpoint.pt.tmp').write_bytes(b'abandoned')
    io.atomic_write(path,lambda stream:stream.write(b'new'))
    assert path.read_bytes()==b'new' and (tmp_path/'checkpoint.pt.tmp').read_bytes()==b'abandoned'


@pytest.mark.skipif(os.name!='nt',reason='Actual Windows file-sharing integration')
def test_real_windows_handle_without_delete_sharing_then_release(tmp_path):
    import ctypes
    from ctypes import wintypes
    api=ctypes.WinDLL('kernel32',use_last_error=True)
    api.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,
                             wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    api.CreateFileW.restype=wintypes.HANDLE
    api.CloseHandle.argtypes=[wintypes.HANDLE];api.CloseHandle.restype=wintypes.BOOL
    path=tmp_path/'locked_checkpoint.pt';path.write_bytes(b'old')
    handle=api.CreateFileW(str(path),0x80000000,3,None,3,0x80,None)
    assert handle!=ctypes.c_void_p(-1).value
    timer=threading.Timer(.15,lambda:api.CloseHandle(handle));timer.start()
    try:
        io.atomic_write(path,lambda stream:stream.write(b'new'))
        assert path.read_bytes()==b'new'
    finally:timer.join()

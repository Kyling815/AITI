"""Bounded atomic research-artifact I/O; never retry training or relax permissions."""
import json
import os
from pathlib import Path
import tempfile
import time

RETRY_DELAYS = (.05, .1, .2, .4, .8, .8, .8)


def replace_bounded(source, target):
    for attempt in range(len(RETRY_DELAYS)+1):
        try:
            os.replace(source, target)
            return
        except PermissionError as exc:
            # Transient Windows access/share/lock errors only. Persistent errors
            # still fail closed; never chmod, disable AV, or alter ACLs.
            if getattr(exc, 'winerror', None) not in (5, 32, 33) or attempt == len(RETRY_DELAYS):
                raise
            print(json.dumps({'event':'CHECKPOINT_IO_RETRY','file':Path(target).name,
                              'attempt':attempt+1,'winerror':exc.winerror}),flush=True)
            time.sleep(RETRY_DELAYS[attempt])


def atomic_write(path, writer):
    path=Path(path)
    # An abandoned temp file cannot prevent the next explicitly authorized attempt.
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+'.',suffix='.tmp',delete=False) as stream:
        temporary=Path(stream.name)
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    replace_bounded(temporary,path)

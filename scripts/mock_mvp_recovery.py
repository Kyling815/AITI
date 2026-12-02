"""Epoch-boundary recovery for the fixed Phase-6 research run, never a release artifact.

The atomic snapshot is authoritative if interruption leaves epochs.jsonl or rolling
BEST ahead/behind it. No mid-epoch continuation and no automatic restart/tuning.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

from backend.app.ai.mock_mvp_training import (
    assert_mvp, checkpoint_metadata, is_better, save_checkpoint,
)
from backend.app.ai.mock_training_loop import _check_optimizer
from backend.app.services.mock_dataset_audit import is_link
from backend.app.ai.mock_checkpoint_io import atomic_write

SCHEMA = 'MOCK_PHASE6_EPOCH_RECOVERY_V1'


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu(v) for v in value)
    return value


def _finite(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def _path(output):
    output = Path(output)
    if (output.parent.name != 'mock_phase_6' or not output.is_dir()
            or any(p.exists() and is_link(p) for p in (output, *output.parents))):
        raise ValueError('Scoped, unlinked, existing Phase6 research directory required')
    path = output / 'last_training_state.pt'
    if path.exists() and is_link(path):
        raise ValueError('Linked recovery checkpoint forbidden')
    return path


def _atomic(path, writer):
    atomic_write(path,writer)


def fork_training_state(parent,output,*,config,environment):
    """Explicit operational recovery into a NEW directory; parent stays immutable.

    Only operational/source-I/O provenance fields may differ. No model, optimizer,
    loss, data, selection, precision or augmentation configuration may change.
    """
    source=_path(parent);destination=_path(output)
    if destination.exists() or (Path(output)/'epochs.jsonl').exists() or (Path(output)/'best_checkpoint.pt').exists():
        raise FileExistsError('Recovery fork requires an empty NEW training destination')
    original=json.loads((Path(parent)/'run_config.json').read_text(encoding='utf-8'))
    old_environment=json.loads((Path(parent)/'environment.json').read_text(encoding='utf-8'))
    operational={'version','source_sha256','recovery','recovery_provenance','initialization_source'}
    contract=lambda c:{k:v for k,v in json.loads(json.dumps(c)).items() if k not in operational}
    if contract(original)!=contract(config) or old_environment!=environment:
        raise ValueError('Recovery fork cannot change frozen learning/data/environment contract')
    provenance=config.get('recovery_provenance',{})
    snapshot_sha=hashlib.sha256(source.read_bytes()).hexdigest()
    if provenance.get('snapshot_sha256')!=snapshot_sha or provenance.get('parent_version')!=original['version']:
        raise ValueError('Explicit recovery source SHA/version required')
    payload=torch.load(source,map_location='cpu',weights_only=True)
    if (payload.get('schema')!=SCHEMA or payload.get('run_version')!=original['version']
            or payload.get('config_sha256')!=_digest(original)
            or payload.get('environment_sha256')!=_digest(environment) or not _finite(payload)
            or payload.get('mock_only') is not True or payload.get('production_eligible') is not False
            or payload.get('registered') is not False or payload.get('test_evaluated') is not False
            or payload.get('phase7_started') is not False):
        raise ValueError('Invalid parent recovery snapshot')
    best=_check_history(payload['history'],payload['epoch'],payload['best_epoch'])
    if payload['best_checkpoint']['metadata']!=checkpoint_metadata(payload['best_epoch'],best,'best',original['version']):
        raise ValueError('Parent recovery BEST provenance invalid')
    payload['run_version']=config['version']
    payload['config_sha256']=_digest(config)
    payload['best_checkpoint']['metadata']=checkpoint_metadata(payload['best_epoch'],best,'best',config['version'])
    payload['recovery_parent_sha256']=snapshot_sha
    _atomic(destination,lambda stream:torch.save(payload,stream))


def _check_history(history, last, best_epoch):
    if (type(last) is not int or not 1 <= last <= 100
            or [x['epoch'] for x in history] != list(range(last+1))
            or history[0]['train'] is not None):
        raise ValueError('Complete contiguous epoch-boundary history required')
    best = None
    selected = None
    for row in history[1:]:
        train, valid = row['train'], row['validation']
        if (train['partition'] != 'train' or train['samples'] != 172 or train['optimizer_steps'] != 172
                or valid['partition'] != 'validation' or valid['samples'] != 38
                or valid['optimizer_steps'] != 0 or valid['epoch'] != row['epoch']
                or train.get('software_smoke_only') is not False or valid.get('software_smoke_only') is not False):
            raise ValueError('Full TRAIN/VALIDATION-only recovery history required')
        if is_better(valid, best):
            best, selected = valid, row['epoch']
    if selected != best_epoch:
        raise ValueError('Recovery BEST selection differs from frozen validation rule')
    return best


def save_training_state(output, model, optimizer, *, history, best_epoch, config, environment,
                        duration_seconds, training_vram, resume_count=0):
    path = _path(output)
    assert_mvp(model)
    _check_optimizer(model, optimizer)
    last = history[-1]['epoch']
    best = _check_history(history, last, best_epoch)
    best_payload = torch.load(path.parent/'best_checkpoint.pt', map_location='cpu', weights_only=True)
    if best_payload['metadata'] != checkpoint_metadata(best_epoch, best, 'best', config['version']):
        raise ValueError('Recovery BEST metadata mismatch')
    numpy_rng = np.random.get_state()
    payload = {
        'schema': SCHEMA, 'run_version': config['version'],
        'config_sha256': _digest(config), 'environment_sha256': _digest(environment),
        'mock_only': True, 'production_eligible': False, 'registered': False,
        'test_evaluated': False, 'phase7_started': False, 'candidate_type': 'RECOVERY_STATE_ONLY_NOT_A_CANDIDATE',
        'epoch': last, 'best_epoch': best_epoch, 'history': history,
        'model_state': _cpu(model.state_dict()), 'optimizer_state': _cpu(optimizer.state_dict()),
        'best_checkpoint': best_payload, 'model_training': model.training,
        'rng': {'python': random.getstate(),
                'numpy': [numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:]],
                'torch_cpu': torch.get_rng_state(),
                'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []},
        'duration_seconds': duration_seconds, 'training_vram': training_vram, 'resume_count': resume_count,
    }
    if not _finite(payload):
        raise ValueError('Nonfinite recovery state forbidden')
    _atomic(path, lambda stream: torch.save(payload, stream))


def restore_training_state(output, model, optimizer, *, config, environment):
    path = _path(output)
    if (path.parent/'result.json').exists() or (path.parent/'failure.json').exists():
        raise ValueError('Completed or failed runs cannot be resumed automatically')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if (payload.get('schema') != SCHEMA or payload.get('run_version') != config['version']
            or payload.get('config_sha256') != _digest(config)
            or payload.get('environment_sha256') != _digest(environment)
            or payload.get('mock_only') is not True or payload.get('production_eligible') is not False
            or payload.get('registered') is not False or payload.get('test_evaluated') is not False
            or payload.get('phase7_started') is not False or not _finite(payload)):
        raise ValueError('Recovery provenance/environment/configuration/finite-state mismatch')
    best = _check_history(payload['history'], payload['epoch'], payload['best_epoch'])
    expected = checkpoint_metadata(payload['best_epoch'], best, 'best', config['version'])
    if payload['best_checkpoint']['metadata'] != expected:
        raise ValueError('Recovery BEST metadata mismatch')
    current_bn = {k: v for k, v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
    if any(not torch.equal(v.cpu(), payload['model_state'][k]) for k, v in current_bn.items()):
        raise ValueError('Frozen BatchNorm changed in recovery state')
    # Verify group settings against a fresh approved optimizer before touching live state.
    old_groups, new_groups = payload['optimizer_state']['param_groups'], optimizer.state_dict()['param_groups']
    if old_groups != new_groups:
        raise ValueError('Recovery optimizer configuration differs')
    rng = payload['rng']
    if len(rng['torch_cuda']) != (torch.cuda.device_count() if torch.cuda.is_initialized() else 0):
        raise ValueError('Recovery CUDA RNG device mismatch')
    random.Random().setstate(rng['python'])
    numpy_state = (rng['numpy'][0], np.array(rng['numpy'][1], dtype=np.uint32), *rng['numpy'][2:])
    np.random.RandomState().set_state(numpy_state)
    torch.Generator().set_state(rng['torch_cpu'])
    model.load_state_dict(payload['model_state'], strict=True)
    optimizer.load_state_dict(payload['optimizer_state'])
    assert_mvp(model)
    _check_optimizer(model, optimizer)
    # Recover our own rolling BEST and JSONL from the same committed epoch snapshot.
    latest = _cpu(model.state_dict())
    model.load_state_dict(payload['best_checkpoint']['model_state'], strict=True)
    save_checkpoint(path.parent/'best_checkpoint.pt', model, expected)
    model.load_state_dict(latest, strict=True)
    model.train(payload['model_training'])
    encoded = ''.join(json.dumps(row, allow_nan=False)+'\n' for row in payload['history']).encode()
    _atomic(path.parent/'epochs.jsonl', lambda stream: stream.write(encoded))
    random.setstate(rng['python'])
    np.random.set_state(numpy_state)
    torch.set_rng_state(rng['torch_cpu'])
    if rng['torch_cuda']:
        torch.cuda.set_rng_state_all(rng['torch_cuda'])
    return payload

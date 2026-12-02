"""Phase 4: ONLY one train batch + one validation batch, no persistent weights.

MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT — NOT PRODUCTION EVIDENCE.
CPU: .venv; actual eager CUDA FP32: .venv-gpu. No full-run CLI exists.
"""

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import weakref

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torchvision

from backend.app.ai.mock_model_baseline import build_mock_baseline, tensor_sha256, parameter_summary
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource, make_mock_dataloader
from backend.app.ai.mock_training_loop import (MockMaskedLoss, build_mock_optimizer, train_one_epoch,
    validate_one_epoch, train_pixel_prevalence, make_training_smoke_loader)


def memory():
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return {'allocated_bytes': torch.cuda.memory_allocated(), 'reserved_bytes': torch.cuda.memory_reserved(),
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
            'device_free_bytes': free, 'device_total_bytes': total}


def run_smoke(device='cpu', *, prevalence=False):
    if device not in ('cpu', 'cuda'):
        raise ValueError('CPU or eager CUDA required')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = {'label': 'MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT', 'disclaimer': 'NOT PRODUCTION EVIDENCE',
              'device': device, 'backend': 'eager_pytorch', 'torch_version': str(torch.__version__),
              'torchvision_version': str(torchvision.__version__), 'cuda_runtime': torch.version.cuda,
              'batch_size': 1, 'dtype': 'float32', 'amp_enabled': False, 'fp16_enabled': False,
              'test_split_used': False, 'full_training_run_started': False, 'candidate_created': False,
              'checkpoint_saved': False, 'phase5_started': False}
    if device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('Required eager CUDA unavailable; do not silently skip')
        properties = torch.cuda.get_device_properties(0)
        if '3050' not in properties.name or torch.cuda.get_device_capability(0) != (8, 6):
            raise RuntimeError('Expected reviewed RTX 3050 compute capability 8.6')
        torch.cuda.empty_cache()
        result['gpu'] = properties.name
        result['memory_cold'] = memory()
        if result['memory_cold']['device_free_bytes'] < 1024**3:
            raise RuntimeError('Less than 1 GiB free: stop without assuming training capacity')
        # Explicit warm library baseline; do not subtract it from reported peaks.
        with torch.no_grad():
            value = torch.ones((16, 16), device='cuda')
            output = value @ value
        del value, output
        gc.collect()
        torch.cuda.empty_cache()
        result['memory_warmed_baseline'] = memory()
        torch.cuda.reset_peak_memory_stats()
    source = MockDatasetSource(ROOT / 'Data/Mock_Data')
    result['split_sha256'] = source.split_sha256
    if prevalence:
        result['train_prevalence'] = train_pixel_prevalence(source)
    model = build_mock_baseline().to(device)
    result['parameters'] = parameter_summary(model)
    result['pretrained_encoder_sha256'] = model.encoder_weights_sha256
    before = {'encoder': tensor_sha256(model.encoder.conv1.weight), 'head': tensor_sha256(model.head.weight)}
    criterion = MockMaskedLoss().to(device)
    optimizer = build_mock_optimizer(model)
    result['optimizer_groups'] = [{'name': g['name'], 'lr': g['lr'], 'weight_decay': g['weight_decay']}
                                  for g in optimizer.param_groups]
    result['train'] = train_one_epoch(model, make_training_smoke_loader(source), criterion,
                                     optimizer, device=device, max_batches=1)
    result['train_foreground_pixels'] = sum(v['target_pixels'] for name, v in result['train']['metrics']['per_class'].items()
                                            if name != 'background')
    if result['train_foreground_pixels'] <= 0:
        raise AssertionError('NG smoke must exercise foreground Dice backward')
    result['encoder_and_head_updated'] = all(tensor_sha256(value) != before[key]
        for key, value in [('encoder', model.encoder.conv1.weight), ('head', model.head.weight)])
    if not result['encoder_and_head_updated']:
        raise AssertionError('The one-batch optimizer step did not update encoder and head')
    if device == 'cuda':
        # Counters captured immediately after TRAIN, before validation.
        result['memory_after_training_step'] = memory()
    before_validation = {key: tensor_sha256(value) for key, value in model.state_dict().items()}
    result['validation'] = validate_one_epoch(model, make_mock_dataloader(source.dataset('validation')),
                                             criterion, device=device, max_batches=1)
    result['validation_state_unchanged'] = all(tensor_sha256(value) == before_validation[key]
                                              for key, value in model.state_dict().items())
    if not result['validation_state_unchanged']:
        raise AssertionError('Validation changed model state')
    refs = [weakref.ref(value) for value in list(model.parameters()) + list(model.buffers())]
    refs += [weakref.ref(value) for state in optimizer.state.values() for value in state.values() if isinstance(value, torch.Tensor)]
    del optimizer, criterion, model
    gc.collect()
    if any(ref() is not None for ref in refs):
        raise AssertionError('Model or optimizer tensor references retained')
    result['model_optimizer_references_released'] = True
    if device == 'cuda':
        torch.cuda.empty_cache()
        result['memory_after_cleanup'] = memory()
        result['cleanup_to_warmed_baseline'] = (
            result['memory_after_cleanup']['allocated_bytes'] == result['memory_warmed_baseline']['allocated_bytes'])
        if not result['cleanup_to_warmed_baseline']:
            raise AssertionError('CUDA allocation did not return to warmed baseline')
    result['passed'] = True
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--prevalence', action='store_true', help='TRAIN-only preaugmentation pixel counts')
    args = parser.parse_args()
    print(json.dumps(run_smoke(args.device, prevalence=args.prevalence), indent=2, allow_nan=False))

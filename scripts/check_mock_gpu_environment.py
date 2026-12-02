"""Phase 3 environment REVIEW CHECKPOINT: eager CUDA only, NO training/JIT/TRT.

Uses the actual Mock loader and existing ResNet18UNet. No persistent weights.
Run in .venv-gpu. Allocated/reserved counters exclude CUDA driver/context RAM.
"""

import argparse
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
import sys
import weakref

# Process-local deterministic setup, before importing/initializing CUDA.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torchvision

from backend.app.ai.mock_model_baseline import (
    RAW_RGB, _seal_loader_batch, build_mock_baseline, capture_baseline_batch,
    forward_mock_baseline, parameter_summary, tensor_sha256, validate_baseline_batch,
)
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from backend.app.ai.dense_feature_extractor import SharedDenseResNet18
from backend.app.services.mock_dataset_audit import CLASSES, DISCLAIMER, LABEL


def memory():
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return {'allocated_bytes': torch.cuda.memory_allocated(), 'reserved_bytes': torch.cuda.memory_reserved(),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
        'device_free_bytes': free, 'device_total_bytes': total}


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    return memory()


def _warm_cublas():
    # Explicit library initialization, not model warmup/benchmark or a hidden
    # subtraction. Report both cold and warm counters, including live peaks.
    with torch.inference_mode():
        value = torch.ones((16, 16), device='cuda')
        output = value @ value
        torch.cuda.synchronize()
    del output, value


def _verify_references_released(result):
    refs = result.pop('_tensor_weakrefs')
    gc.collect()
    if any(reference() is not None for reference in refs):
        raise ValueError('A model parameter/buffer/input/output tensor is still referenced')
    result['all_model_input_output_tensor_references_released'] = True


def _plain_resnet_smoke():
    torch.cuda.reset_peak_memory_stats()
    model = torchvision.models.resnet18(weights=None).eval().to('cuda')
    images = torch.full((1, 3, 256, 256), 0.5, dtype=torch.float32, device='cuda')
    with torch.inference_mode():
        logits = model(images)
    if logits.shape != (1, 1000) or not torch.isfinite(logits).all():
        raise ValueError('Plain torchvision ResNet18 eager CUDA smoke failed')
    result = {'backend': 'eager_pytorch', 'input_shape': list(images.shape), 'output_shape': list(logits.shape),
        'finite_logits': True, 'weights': 'None_SOFTWARE_SMOKE_ONLY', 'memory_live': memory()}
    result['_tensor_weakrefs'] = [weakref.ref(tensor) for tensor in [*model.parameters(), *model.buffers(), images, logits]]
    del logits, images, model
    return result


def _normalization_guards(batch):
    mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    cases = {'actual_loader_double_normalization': replace(batch, image=(batch.image - mean) / std),
        'declared_external_normalization': replace(batch, normalization='imagenet_normalized_once')}
    # A concrete counterexample to range-only detection: both tensors are [0,1].
    raw = (mean + std * 0.5).expand(1, 3, 256, 256).clone()
    analytical = _seal_loader_batch({'image': raw, 'mask': torch.zeros((1, 256, 256), dtype=torch.int64),
        'valid_pixels': torch.ones((1, 256, 256), dtype=torch.bool), 'sample_id': ['RAM_SOFTWARE_FIXTURE_NOT_DATASET']}, batch.split_sha256)
    in_range = (raw - mean) / std
    if in_range.min() < 0 or in_range.max() > 1:
        raise ValueError('Analytical in-range counterexample setup failed')
    cases['double_normalization_even_when_in_range'] = replace(analytical, image=in_range)
    for name, altered in cases.items():
        try:
            validate_baseline_batch(altered)
        except ValueError:
            continue
        raise ValueError(f'Failed to reject {name}')
    return {name: 'REJECTED_AS_REQUIRED' for name in cases}


def _actual_model_smoke(source):
    batch = capture_baseline_batch(source.dataset('validation'))
    guards = _normalization_guards(batch)
    model = build_mock_baseline()
    state = {k: tensor_sha256(v) for k, v in model.state_dict().items()}
    counts = parameter_summary(model)
    # Isolated CPU instance only; never access the serving anomaly cache/registry.
    anomaly = SharedDenseResNet18(device='cpu', use_pretrained_weights=True)
    anomaly_before = {k: tensor_sha256(v) for k, v in anomaly.model.state_dict().items()}
    anomaly_storage = {v.untyped_storage().data_ptr() for v in anomaly.model.state_dict().values()}
    independent = not any(v.untyped_storage().data_ptr() in anomaly_storage for v in model.state_dict().values())
    if not independent:
        raise ValueError('Supervised model shares storage with isolated anomaly encoder')
    cpu = forward_mock_baseline(model, batch).logits.clone()
    if anomaly_before != {k: tensor_sha256(v) for k, v in anomaly.model.state_dict().items()}:
        raise ValueError('Isolated anomaly state changed')
    del anomaly
    gpu_batch = replace(batch, image=batch.image.to('cuda'), mask=batch.mask.to('cuda'), valid_pixels=batch.valid_pixels.to('cuda'))
    model = model.to('cuda')
    torch.cuda.reset_peak_memory_stats()
    first = forward_mock_baseline(model, gpu_batch)
    second = forward_mock_baseline(model, gpu_batch)
    if not torch.equal(first.logits, second.logits):
        raise ValueError('Repeated eager CUDA eval output is not bitwise deterministic')
    if not torch.equal(first.valid_pixels, gpu_batch.valid_pixels) or not torch.equal(first.mask, gpu_batch.mask):
        raise ValueError('Valid-region supervision was discarded')
    cpu_from_gpu = first.logits.cpu()
    max_abs = float((cpu - cpu_from_gpu).abs().max())
    # Predeclared numerical software tolerance, NOT quality/customer acceptance.
    close = torch.allclose(cpu, cpu_from_gpu, atol=1e-4, rtol=1e-4)
    if not close:
        raise ValueError(f'CPU/eager CUDA numerical check failed; max_abs={max_abs}')
    if state != {k: tensor_sha256(v) for k, v in model.state_dict().items()} or any(p.grad is not None for p in model.parameters()):
        raise ValueError('Unexpected state/gradient mutation during eager inference')
    result = {'backend': 'eager_pytorch', 'class': type(model).__name__, 'taxonomy': list(CLASSES),
        'pretrained_encoder_sha256': model.encoder_weights_sha256, 'decoder_and_head': 'RANDOM_UNTRAINED',
        'input_shape': list(gpu_batch.image.shape), 'output_shape': list(first.logits.shape), 'dtype': str(first.logits.dtype),
        'finite_logits': True, 'raw_logits': True, 'normalization_count': 1, 'normalization_guards': guards,
        'valid_pixels_preserved': True, 'valid_pixel_count': int(first.valid_pixels.sum()),
        'repeat_bitwise_equal': True, 'state_unchanged': True, 'parameter_summary': counts,
        'independent_from_anomaly_parameter_and_buffer_storage': independent,
        'isolated_anomaly_state_unchanged': True, 'serving_anomaly_cache_accessed': False,
        'cpu_cuda_numeric_check': {'atol': 1e-4, 'rtol': 1e-4, 'passed': bool(close), 'max_abs': max_abs},
        'memory_live': memory(), 'sample_ids': list(batch.sample_ids)}
    result['_tensor_weakrefs'] = [weakref.ref(tensor) for tensor in [*model.parameters(), *model.buffers(),
        gpu_batch.image, gpu_batch.mask, gpu_batch.valid_pixels, first.logits, second.logits]]
    del second, first, gpu_batch, model
    return result


def inspect_gpu(root):
    if not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; no CPU/TorchScript/TensorRT substitute')
    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    if 'RTX 3050' not in name or capability != (8, 6) or 'sm_86' not in torch.cuda.get_arch_list():
        raise ValueError('Expected RTX 3050 compute capability 8.6 and native sm_86 wheel support')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.init()
    cold = cleanup()
    if cold['device_free_bytes'] < 1024**3:
        raise ValueError('Less than 1 GiB free VRAM; refuse even batch=1 smoke safely')
    _warm_cublas()
    baseline = cleanup()
    plain = _plain_resnet_smoke()
    _verify_references_released(plain)
    plain_cleanup = cleanup()
    source = MockDatasetSource(root)
    actual = _actual_model_smoke(source)
    _verify_references_released(actual)
    final = cleanup()
    clean = final['allocated_bytes'] == baseline['allocated_bytes'] and final['reserved_bytes'] <= baseline['reserved_bytes']
    if not clean or plain_cleanup['allocated_bytes'] != baseline['allocated_bytes']:
        raise ValueError('CUDA cleanup baseline mismatch: ' + json.dumps({'baseline': baseline,
            'after_plain': plain_cleanup, 'after_actual': final}))
    return {'phase': 3, 'checkpoint': 'GPU_ENVIRONMENT_AND_ACTUAL_EAGER_CUDA_REVIEW',
        'label': LABEL, 'disclaimer': DISCLAIMER, 'status': 'ENVIRONMENT_EAGER_CUDA_SMOKE_PASS_WAITING_REVIEW',
        'python': sys.version, 'executable': sys.executable, 'torch': torch.__version__, 'torchvision': torchvision.__version__,
        'cuda_runtime_build': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(), 'cuda_available': True,
        'gpu_name': name, 'compute_capability': list(capability), 'cuda_arches': torch.cuda.get_arch_list(),
        'batch_size': 1, 'batch_2_tested': False, 'batch_4_tested': False, 'fp32_only': True, 'amp_used': False,
        'cold_memory': cold, 'library_warmed_baseline_memory': baseline,
        'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'],
        'baseline_definition': 'Explicit small GEMM initializes cuBLAS before any model; all peaks include this workspace. No private clearing API or cache-disabling workaround.',
        'plain_resnet18': plain, 'plain_resnet_cleanup': plain_cleanup,
        'actual_phase3_model': actual, 'final_cleanup': final, 'cleanup_verified': clean,
        'memory_caveat': 'PyTorch allocator counters exclude CUDA driver/context and other-process VRAM; not training memory or a pipeline benchmark.',
        'split_sha256': source.split_sha256, 'dataset_counts': {p: d['images'] for p, d in source.split['partitions'].items()},
        'validation_test_components': {'validation': 1, 'test': 1},
        'warning': 'One connected lineage component in EACH holdout: NOT independent production-generalization evidence.',
        'training_started': False, 'loss_implemented': False, 'candidate_created': False, 'artifacts_persisted': False,
        'torchscript_used': False, 'tensorrt_used': False, 'fp16_enabled': False, 'production_approved': False,
        'phase3_full_completion_claimed': False, 'phase4_started': False,
        'model_metrics': {'recall': None, 'precision': None, 'f1': None, 'iou': None, 'dice': None}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'Data/Mock_Data', help='Override for TEMP structural fixtures only')
    args = parser.parse_args()
    try:
        print(json.dumps(inspect_gpu(args.root), indent=2))
        return 0
    except Exception as exc:
        # Process termination also releases its CUDA context; never retry batch=2/4.
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        print(json.dumps({'phase': 3, 'label': LABEL, 'disclaimer': DISCLAIMER, 'status': 'ERROR_STOP_NO_TRAINING',
            'error_type': type(exc).__name__, 'message': str(exc), 'training_started': False}), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

"""One approved Phase 5B bounded retry; no tuning flags, checkpoints or Phase 6."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import weakref

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torchvision

from backend.app.ai.mock_model_baseline import build_mock_baseline, tensor_sha256
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from backend.app.ai.mock_tiny_overfit import TinyOverfitConfig, overfit_checks
from backend.app.ai.mock_tiny_weighted_retry import (
    APPROVED_WEIGHTS, WEIGHT_SOURCE, CLASSIFICATION_RULE, verify_weight_source,
    WeightedTinyLoss, train_weighted_tiny_epoch, evaluate_weighted_tiny,
    comparison_values, classify_comparison,
)
from backend.app.ai.mock_training_loop import build_mock_optimizer
from backend.app.services.mock_dataset_audit import is_link
from scripts.run_mock_tiny_diagnostics import ORIGINAL, verify_reference, summary_row
from scripts.run_mock_tiny_overfit import json_new, memory, write_curve, write_visuals

DEV_ROOT = ROOT / 'docs/training/development/mock_phase_5b'
PHASE4 = ROOT / 'docs/training/mock_phase_4_training_loop_report.json'


def new_directory(version):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', version):
        raise ValueError('Safe NEW Phase 5B version required')
    for path in (DEV_ROOT, *DEV_ROOT.parents):
        if path.exists() and is_link(path):
            raise ValueError('No links/junctions in artifact destination')
    DEV_ROOT.mkdir(parents=True, exist_ok=True)
    result = DEV_ROOT / version
    result.mkdir(exist_ok=False)
    return result


def run(version):
    if (not torch.cuda.is_available() or '3050' not in torch.cuda.get_device_name(0)
            or torch.cuda.get_device_capability(0) != (8, 6)):
        raise RuntimeError('Reviewed RTX 3050 eager CUDA 8.6 required; no fallback')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if memory()['device_free_bytes'] < 1024**3:
        raise RuntimeError('Less than 1 GiB free GPU memory; stop safely')
    reference = json.loads(ORIGINAL.read_text(encoding='utf-8'))
    verify_weight_source(json.loads(PHASE4.read_text(encoding='utf-8')))
    source = MockDatasetSource(ROOT / 'Data/Mock_Data')
    dataset = verify_reference(reference, source)
    config = TinyOverfitConfig(**reference['config']['criteria_declared_before_training'])
    output = new_directory(version)
    metadata = {**reference['config'], 'phase': '5B', 'version': version,
        'class_weights': list(APPROVED_WEIGHTS), 'only_training_change': 'CE.class_weights',
        'weight_source': str(PHASE4.relative_to(ROOT)), 'weight_source_property': WEIGHT_SOURCE,
        'weight_source_sha256': hashlib.sha256(PHASE4.read_bytes()).hexdigest(),
        'original_result_sha256': hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),
        'classification_rule': CLASSIFICATION_RULE,
        'loss_reduction_reference': 'own weighted Phase 5B epoch 0, NOT Phase 5 unweighted loss',
        'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
        'cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
        'new_code_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in (
            'backend/app/ai/mock_tiny_weighted_retry.py', 'scripts/run_mock_tiny_weighted_retry.py')},
        'production_candidate_created': False, 'phase6_started': False}
    json_new(output / 'run_config.json', metadata)
    print(json.dumps({'event': 'PREDECLARED', 'directory': str(output), 'class_weights': APPROVED_WEIGHTS}), flush=True)
    with torch.no_grad():
        value = torch.ones((16, 16), device='cuda')
        product = value @ value
    del value, product
    torch.cuda.empty_cache()
    warm = memory()
    model = build_mock_baseline(seed=reference['config']['seed']).to('cuda')
    criterion, optimizer = WeightedTinyLoss().to('cuda'), build_mock_optimizer(model)
    bn_before = {k: tensor_sha256(v) for k, v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
    initial, initial_diagnostics, visuals = evaluate_weighted_tiny(model, dataset, device='cuda', epoch=0)
    # Changing loss must not change initialization or untrained hard predictions.
    if initial['metrics'] != reference['initial']['metrics'] or initial['per_image'] != reference['initial']['per_image']:
        raise ValueError('Initialization/input or hard-metric contract diverged from original')
    del visuals
    history = []
    streak, succeeded, final, failure = 0, False, initial, None
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        with (output / 'epochs.jsonl').open('x', encoding='utf-8') as epochs, \
             (output / 'sample_diagnostics.jsonl').open('x', encoding='utf-8') as samples:
            diagnostics = initial_diagnostics
            for epoch in range(101):
                train = None
                if epoch:
                    train = train_weighted_tiny_epoch(model, dataset, criterion, optimizer, device='cuda', epoch=epoch)
                    final, diagnostics, visuals = evaluate_weighted_tiny(model, dataset, device='cuda', epoch=epoch)
                    del visuals
                checks = overfit_checks(initial, final, config)
                streak = streak + 1 if epoch and checks['all_met'] else 0
                row = summary_row(epoch, final, optimizer, train)
                row.update(ce_class_weighted=True, good_foreground_fraction=comparison_values(final)['good_foreground_fraction'],
                    checks=checks, criteria_streak=streak,
                    optimizer_steps=train['optimizer_steps'] if train else 0,
                    finite_gradient_parameter_tensors=train['finite_gradient_parameter_tensors'] if train else None)
                history.append(row)
                epochs.write(json.dumps(row, allow_nan=False) + '\n')
                for item in diagnostics:
                    samples.write(json.dumps(item, allow_nan=False) + '\n')
                epochs.flush()
                samples.flush()
                print(json.dumps({'event': 'EPOCH', 'epoch': epoch, 'weighted_loss': row['eval_total'],
                    'dice': row['foreground_mean_dice'], 'iou': row['foreground_mean_iou'], 'streak': streak}), flush=True)
                if streak >= config.consecutive_epochs:
                    succeeded = True
                    break
        torch.cuda.synchronize()
        duration = time.perf_counter() - start
        measured = memory()
        bn_unchanged = all(tensor_sha256(v) == bn_before[k] for k, v in model.state_dict().items() if k in bn_before)
        if not bn_unchanged:
            raise ValueError('Frozen BatchNorm state changed')
        final_repeat, final_diagnostics, visuals = evaluate_weighted_tiny(model, dataset, device='cuda', epoch=history[-1]['epoch'])
        if final_repeat != final:
            raise ValueError('Deterministic final evaluation failed')
        write_visuals(output, visuals)
        write_curve(output, history)
        del visuals
        result = {'phase': '5B', 'version': version, 'label': 'MOCK / SYNTHETIC DEVELOPMENT ONLY; NOT PRODUCTION EVIDENCE',
            'config': metadata, 'selected_samples': reference['selected_samples'], 'initial': initial, 'final': final,
            'initial_diagnostics': initial_diagnostics, 'final_diagnostics': final_diagnostics,
            'history': history, 'epochs_used': history[-1]['epoch'],
            'optimizer_steps': sum(r['optimizer_steps'] for r in history),
            'epochs_to_success': history[-1]['epoch'] if succeeded else None,
            'overfit_succeeded': succeeded, 'last_checks': overfit_checks(initial, final, config),
            'comparison': {'phase5': comparison_values(reference['final']), 'phase5b': comparison_values(final)},
            'classification': classify_comparison(reference['final'], final, succeeded=succeeded),
            'frozen_batchnorm_state_unchanged': bn_unchanged,
            'initial_hard_metrics_identical_to_phase5': True, 'deterministic_final_evaluation': True,
            'duration_seconds_train_eval_logging': duration,
            'vram_warm_baseline': warm, 'vram_training_window': measured,
            'checkpoint_saved': False, 'production_candidate_created': False, 'registered': False,
            'validation_test_used_for_experiment': False, 'phase6_started': False,
            'amp_enabled': False, 'fp16_enabled': False, 'failure': failure}
    except Exception as exc:
        json_new(output / 'failure.json', {'type': type(exc).__name__, 'message': str(exc), 'phase6_started': False})
        raise
    refs = [weakref.ref(p) for p in model.parameters()]
    refs += [weakref.ref(v) for state in optimizer.state.values() for v in state.values() if isinstance(v, torch.Tensor)]
    del model, optimizer, criterion
    gc.collect()
    torch.cuda.empty_cache()
    result['model_optimizer_references_released'] = all(ref() is None for ref in refs)
    result['vram_after_cleanup'] = memory()
    result['cleanup_to_warm_baseline'] = result['vram_after_cleanup']['allocated_bytes'] == warm['allocated_bytes']
    if not result['model_optimizer_references_released'] or not result['cleanup_to_warm_baseline']:
        raise ValueError('Cleanup failed; no success report permitted')
    json_new(output / 'result.json', result)
    print(json.dumps({'event': 'COMPLETE', 'result': str(output / 'result.json'),
        'classification': result['classification'], 'overfit_succeeded': succeeded}), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True, help='NEW exclusive development directory')
    args = parser.parse_args()
    run(args.version)

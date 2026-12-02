"""Phase 5A: EXACT failed Phase 5 configuration + observations only.

New diagnostic snapshots are NOT candidates and are NEVER registered.
No flags for LR, weights, subset, precision, epochs or Phase 5B.
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import weakref

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw
import torch
import torchvision

from backend.app.ai.mock_model_baseline import build_mock_baseline, tensor_sha256
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from backend.app.ai.mock_tiny_overfit import TinyTrainDataset, TinyOverfitConfig, train_tiny_epoch, overfit_checks
from backend.app.ai.mock_training_loop import build_mock_optimizer
from backend.app.ai.mock_tiny_diagnostics import DiagnosticTinyLoss, attach_gradient_logging, evaluate_observed, save_diagnostic_checkpoint
from backend.app.services.mock_dataset_audit import CLASSES, is_link
from scripts.run_mock_tiny_overfit import PALETTE, json_new, save_png_new, memory, write_curve

DEV_ROOT = ROOT / 'docs/training/development/mock_phase_5a'
ORIGINAL = ROOT / 'docs/training/development/mock_phase_5/20261019_tiny_v1/result.json'
SNAPSHOTS = (0, 10, 25, 50, 75, 100)


def new_directory(version):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', version):
        raise ValueError('Safe NEW diagnostic version required')
    for path in [DEV_ROOT, *DEV_ROOT.parents]:
        if path.exists() and is_link(path):
            raise ValueError('Diagnostic directory must not traverse links')
    if shutil.disk_usage(ROOT).free < 2 * 1024**3:
        raise RuntimeError('At least 2 GiB free required for diagnostic-only snapshots')
    DEV_ROOT.mkdir(parents=True, exist_ok=True)
    path = DEV_ROOT / version
    path.mkdir(exist_ok=False)
    return path


def verify_reference(reference, source):
    config = reference['config']
    expected = {'seed': 42, 'input_size': 256, 'batch_size': 1, 'precision': 'FP32',
        'encoder_lr': 3e-5, 'decoder_lr': 3e-4, 'weight_decay': 0.01, 'class_weights': None,
        'augmentation': False, 'amp': False, 'fp16': False, 'scheduler': None, 'focal_loss': False}
    if reference['overfit_succeeded'] or reference['epochs_used'] != 100 or reference['optimizer_steps'] != 400:
        raise ValueError('Only original FAILED 100-epoch experiment can be replayed')
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError('Original configuration contract mismatch')
    if TinyOverfitConfig(**config['criteria_declared_before_training']) != TinyOverfitConfig():
        raise ValueError('Criteria mismatch')
    if config['criteria_declared_before_training']['max_epochs'] != 100:
        raise ValueError('Original 100-epoch bound required')
    for name, digest in config['code_sha256'].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Approved original source changed: {name}')
    if (source.split_sha256 != config['split_sha256'] or source.split['manifest']['sha256'] != config['manifest_sha256']
            or source.split['source_inventory_sha256'] != config['source_inventory_sha256']):
        raise ValueError('Immutable dataset provenance mismatch')
    ids = tuple(s['sample_id'] for s in reference['selected_samples'])
    data = TinyTrainDataset(source, ids)
    for (sample, _), selected in zip(data.records, reference['selected_samples']):
        if (sample.split != 'train' or sample.fabric_id != selected['fabric_id']
                or sample.image_sha256 != selected['image_sha256'] or sample.mask_sha256 != selected['mask_sha256']
                or sample.source_sha256 != selected['source_sha256']):
            raise ValueError('Original selected sample identity mismatch')
    return data


def assert_replay_row(actual, expected, *, atol=1e-6):
    """Predeclared numeric software tolerance, NOT a quality threshold."""
    numeric = ('eval_total', 'eval_ce', 'eval_dice_loss', 'foreground_mean_dice', 'foreground_mean_iou',
               'online_train_loss', 'train_cross_entropy', 'train_dice_loss')
    for key in numeric:
        a, b = actual.get(key), expected.get(key)
        if a is None or b is None:
            if a is not b:
                raise ValueError(f'Replay diverged at {key}')
        elif abs(a - b) > atol:
            raise ValueError(f'Replay numeric divergence at epoch {actual["epoch"]}, {key}: {a} != {b}')
    if actual['learning_rates'] != expected['learning_rates']:
        raise ValueError('Replay learning rates changed')
    for key in ('per_class_recall', 'per_class_dice'):
        for c, b in expected[key].items():
            a = actual[key][c]
            if (a is None) != (b is None) or (a is not None and abs(a - b) > atol):
                raise ValueError('Replay hard class metrics diverged')
    return all(actual.get(key) == expected.get(key) for key in numeric)


def write_snapshot(output, epoch, model, optimizer, rows, maps, metadata):
    path = output / f'epoch_{epoch:03d}'
    path.mkdir(exist_ok=False)
    save_diagnostic_checkpoint(path / 'diagnostic_state.pt', model, optimizer, epoch=epoch, metadata=metadata)
    json_new(path / 'samples.json', rows)
    sheet = Image.new('RGB', (1536, 4 * 286 + 120), 'white')
    draw = ImageDraw.Draw(sheet)
    for row_index, item in enumerate(maps):
        sample_path = path / item['sample_id']
        sample_path.mkdir(exist_ok=False)
        valid = item['valid'].numpy()
        image = np.round(item['image'].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        target = np.where(valid, item['target'].numpy(), 0).astype(np.uint8)
        prediction = np.where(valid, item['prediction'].numpy(), 0).astype(np.uint8)
        gt_color, pred_color = PALETTE[target].copy(), PALETTE[prediction].copy()
        gt_color[~valid], pred_color[~valid] = 100, 100
        probability_maps = {}
        for key, name in [('gt_class_probability', 'gt_class_probability.png'),
                          ('background_probability', 'background_probability.png'),
                          ('wrong_class_probability', 'strongest_wrong_foreground_probability.png')]:
            value = np.round(item[key].numpy().clip(0, 1) * 255).astype(np.uint8)
            value[~valid] = 100
            probability_maps[name] = value
        products = {'input.png': image, 'gt_mask_ids.png': target, 'predicted_mask_ids.png': prediction,
            'gt_color.png': gt_color, 'prediction_color.png': pred_color, **probability_maps}
        for name, array in products.items():
            save_png_new(sample_path / name, Image.fromarray(array))
        y = row_index * 286
        draw.text((5, y), f'epoch {epoch}: {item["sample_id"]}', fill='black')
        panels = [('Input', image), ('GT class IDs', gt_color), ('Predicted IDs', pred_color),
            (f'P(GT class {item["class_id"]})', probability_maps['gt_class_probability.png']),
            ('P(background)', probability_maps['background_probability.png']),
            (f'P(wrong FG class {item["wrong_foreground_class_id"]})', probability_maps['strongest_wrong_foreground_probability.png'])]
        for column, (title, array) in enumerate(panels):
            draw.text((column * 256 + 5, y + 15), title, fill='black')
            sheet.paste(Image.fromarray(array).convert('RGB'), (column * 256, y + 30))
    y = 4 * 286 + 5
    draw.text((5, y), 'DIAGNOSTIC ONLY - NOT A CANDIDATE. Probability grayscale fixed [0,1]: black=0, white=1, padding=gray.', fill='black')
    for i, name in enumerate(CLASSES):
        x, top = (i % 3) * 500 + 5, y + 22 + (i // 3) * 24
        draw.rectangle((x, top, x + 12, top + 12), fill=tuple(int(v) for v in PALETTE[i]))
        draw.text((x + 18, top), f'{i}: {name}', fill='black')
    save_png_new(path / 'contact_sheet.png', sheet)


def summary_row(epoch, summary, optimizer, train=None):
    return {'epoch': epoch, 'online_train_loss': train['loss'] if train else None,
        'train_cross_entropy': train['cross_entropy'] if train else None,
        'train_dice_loss': train['foreground_dice_loss'] if train else None,
        'eval_total': summary['total'], 'eval_ce': summary['cross_entropy'], 'eval_dice_loss': summary['foreground_dice_loss'],
        'foreground_mean_dice': summary['metrics']['mean_dice'], 'foreground_mean_iou': summary['metrics']['mean_iou'],
        'per_class_recall': {k: v['recall'] for k, v in summary['metrics']['per_class'].items()},
        'per_class_dice': {k: v['dice'] for k, v in summary['metrics']['per_class'].items()},
        'learning_rates': [g['lr'] for g in optimizer.param_groups]}


def run(version):
    if not torch.cuda.is_available() or '3050' not in torch.cuda.get_device_name(0) or torch.cuda.get_device_capability(0) != (8, 6):
        raise RuntimeError('Reviewed RTX3050 eager CUDA8.6 required; no fallback')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if memory()['device_free_bytes'] < 1024**3:
        raise RuntimeError('Insufficient free GPU memory for safe diagnostics')
    reference = json.loads(ORIGINAL.read_text(encoding='utf-8'))
    source = MockDatasetSource(ROOT / 'Data/Mock_Data')
    dataset = verify_reference(reference, source)
    config = TinyOverfitConfig(**reference['config']['criteria_declared_before_training'])
    output = new_directory(version)
    metadata = {'phase': '5A', 'purpose': 'DIAGNOSTIC ONLY — NOT MODEL CANDIDATES', 'release_eligible': False,
        'original_phase5_status': 'FAILED', 'selected_samples': reference['selected_samples'],
        'original_config': reference['config'], 'snapshot_epochs': list(SNAPSHOTS),
        'numeric_replay_atol': 1e-6, 'version': version, 'torch': str(torch.__version__),
        'torchvision': str(torchvision.__version__), 'source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ('backend/app/ai/mock_tiny_diagnostics.py', 'scripts/run_mock_tiny_diagnostics.py')}}
    json_new(output / 'run_config.json', metadata)
    print(json.dumps({'event': 'PREDECLARED', 'directory': str(output), 'epochs': 100, 'snapshot_epochs': SNAPSHOTS}), flush=True)
    with torch.no_grad():
        value = torch.ones((16, 16), device='cuda')
        product = value @ value
    del value, product
    torch.cuda.empty_cache()
    warm = memory()
    model = build_mock_baseline(seed=reference['config']['seed']).to('cuda')
    criterion = DiagnosticTinyLoss({s['class_id']: s['sample_id'] for s in reference['selected_samples']}).to('cuda')
    optimizer = build_mock_optimizer(model)
    handle = attach_gradient_logging(model, optimizer, criterion)
    bn_before = {k: tensor_sha256(v) for k, v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
    initial, rows, maps = evaluate_observed(model, dataset, device='cuda', epoch=0, capture_maps=True)
    history = [summary_row(0, initial, optimizer)]
    exact = [assert_replay_row(history[0], reference['history'][0])]
    write_snapshot(output, 0, model, optimizer, rows, maps, metadata)
    del maps
    sample_rows = list(rows)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        with (output / 'epochs.jsonl').open('x', encoding='utf-8') as epochs_stream, \
             (output / 'sample_diagnostics.jsonl').open('x', encoding='utf-8') as samples_stream, \
             (output / 'gradient_steps.jsonl').open('x', encoding='utf-8') as gradients_stream:
            epochs_stream.write(json.dumps(history[0], allow_nan=False) + '\n')
            for row in rows:
                samples_stream.write(json.dumps(row, allow_nan=False) + '\n')
            for epoch in range(1, 101):
                criterion.epoch = epoch
                offset = len(criterion.step_rows)
                train = train_tiny_epoch(model, dataset, criterion, optimizer, device='cuda', epoch=epoch)
                final, rows, maps = evaluate_observed(model, dataset, device='cuda', epoch=epoch, capture_maps=epoch in SNAPSHOTS)
                row = summary_row(epoch, final, optimizer, train)
                exact.append(assert_replay_row(row, reference['history'][epoch]))
                history.append(row)
                sample_rows.extend(rows)
                epochs_stream.write(json.dumps(row, allow_nan=False) + '\n')
                for item in rows:
                    samples_stream.write(json.dumps(item, allow_nan=False) + '\n')
                for item in criterion.step_rows[offset:]:
                    gradients_stream.write(json.dumps(item, allow_nan=False) + '\n')
                for stream in (epochs_stream, samples_stream, gradients_stream):
                    stream.flush()
                if epoch in SNAPSHOTS:
                    write_snapshot(output, epoch, model, optimizer, rows, maps, metadata)
                del maps
                print(json.dumps({'event': 'EPOCH', 'epoch': epoch, 'loss': row['eval_total'],
                    'dice': row['foreground_mean_dice'], 'exact_match_original': exact[-1]}), flush=True)
        torch.cuda.synchronize()
        duration = time.perf_counter() - start
        measured = memory()
        if len(criterion.step_rows) != 400 or len(sample_rows) != 404:
            raise ValueError('Incomplete diagnostic record coverage')
        bn_unchanged = all(tensor_sha256(v) == bn_before[k] for k, v in model.state_dict().items() if k in bn_before)
        if not bn_unchanged:
            raise ValueError('Frozen BN state changed')
        checks = overfit_checks(initial, final, config)
        result = {'phase': '5A', 'version': version, 'label': 'MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT',
            'disclaimer': 'NOT PRODUCTION EVIDENCE', 'original_phase5_status': 'FAILED',
            'metadata': metadata, 'initial': initial, 'final': final, 'history': history,
            'epochs_used': 100, 'optimizer_steps': 400, 'sample_records': 404, 'gradient_records': 400,
            'snapshot_epochs': list(SNAPSHOTS), 'all_epoch_metrics_exact_match_original': all(exact),
            'numeric_replay_tolerance_passed': True, 'last_checks': checks,
            'tiny_overfit_gate': 'FAILED' if not checks['all_met'] else 'UNEXPECTED_REPLAY_CHANGE_REQUIRES_REVIEW',
            'frozen_batchnorm_state_unchanged': bn_unchanged, 'duration_seconds_including_logging_snapshots': duration,
            'vram_warm_baseline': warm, 'vram_diagnostic_window': measured,
            'production_candidate_created': False, 'registered': False, 'phase5b_started': False, 'phase6_started': False,
            'hyperparameters_changed': False, 'gradient_modifications': False, 'validation_test_used_for_experiment': False}
        write_curve(output, history)
    except Exception as exc:
        json_new(output / 'diagnostic_failure.json', {'type': type(exc).__name__, 'message': str(exc),
            'phase5_original_status': 'FAILED', 'phase5b_started': False, 'phase6_started': False})
        raise
    finally:
        handle.remove()
    refs = [weakref.ref(v) for v in model.parameters()]
    refs += [weakref.ref(v) for state in optimizer.state.values() for v in state.values() if isinstance(v, torch.Tensor)]
    del optimizer, model, criterion
    gc.collect()
    torch.cuda.empty_cache()
    result['model_optimizer_references_released'] = all(ref() is None for ref in refs)
    result['vram_after_cleanup'] = memory()
    result['cleanup_to_warm_baseline'] = result['vram_after_cleanup']['allocated_bytes'] == warm['allocated_bytes']
    if not result['model_optimizer_references_released'] or not result['cleanup_to_warm_baseline']:
        raise ValueError('Diagnostic model/optimizer cleanup failed')
    json_new(output / 'result.json', result)
    print(json.dumps({'event': 'COMPLETE', 'path': str(output / 'result.json'),
        'exact_replay': all(exact), 'original_status': 'FAILED', 'gate': result['tiny_overfit_gate']}), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True, help='NEW versioned diagnostic directory, never original Phase5')
    args = parser.parse_args()
    run(args.version)

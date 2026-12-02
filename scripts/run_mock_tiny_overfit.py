"""Bounded Phase 5 RTX 3050 tiny-TRAIN memorization; no weights saved.

MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT — NOT PRODUCTION EVIDENCE.
No full training, held-out selection, production candidate or Phase 6.
"""

import argparse
from dataclasses import asdict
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

import numpy as np
from PIL import Image, ImageDraw
import torch
import torchvision

from backend.app.ai.mock_model_baseline import build_mock_baseline, tensor_sha256
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from backend.app.ai.mock_tiny_overfit import (TinyOverfitConfig, TinyTrainDataset, LoggedTinyLoss,
    select_tiny_samples, config_document, train_tiny_epoch, evaluate_tiny_train, overfit_checks)
from backend.app.ai.mock_training_loop import build_mock_optimizer
from backend.app.services.mock_dataset_audit import CLASSES, is_link

DEV_ROOT = ROOT / 'docs/training/development/mock_phase_5'
PALETTE = np.array([(0, 0, 0), (0, 220, 255), (255, 150, 40), (255, 235, 30),
    (255, 60, 100), (60, 220, 80), (160, 80, 255), (255, 80, 220), (80, 140, 255)], dtype=np.uint8)


def json_new(path, payload):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def new_directory(version):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', version):
        raise ValueError('Safe new version label required')
    for path in [DEV_ROOT, *DEV_ROOT.parents]:
        if path.exists() and is_link(path):
            raise ValueError('Development directory must not traverse links/junctions')
    DEV_ROOT.mkdir(parents=True, exist_ok=True)
    result = DEV_ROOT / version
    result.mkdir(exist_ok=False)
    return result


def save_png_new(path, value):
    with path.open('xb') as stream:
        value.save(stream, format='PNG')


def write_visuals(output, visuals):
    """Derived scientific plots, not annotation generation or source editing."""
    sheet = Image.new('RGB', (1024, len(visuals) * 286 + 130), 'white')
    sheet_draw = ImageDraw.Draw(sheet)
    paths = []
    for row, item in enumerate(visuals):
        sample_id = item['sample_id']
        sample_dir = output / sample_id
        sample_dir.mkdir(exist_ok=False)
        image = np.round(item['image'].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        gt, pred = item['target'].numpy().astype(np.uint8), item['prediction'].numpy().astype(np.uint8)
        valid = item['valid'].numpy()
        gt, pred = np.where(valid, gt, 0).astype(np.uint8), np.where(valid, pred, 0).astype(np.uint8)
        gt_color, pred_color = PALETTE[gt].copy(), PALETTE[pred].copy()
        gt_color[~valid] = (100, 100, 100)
        pred_color[~valid] = (100, 100, 100)
        # GT outline green, prediction outline magenta; overlap becomes white.
        def edge(mask):
            fg = (mask > 0) & valid
            inside = fg.copy()
            inside[1:] &= fg[:-1]
            inside[:-1] &= fg[1:]
            inside[:, 1:] &= fg[:, :-1]
            inside[:, :-1] &= fg[:, 1:]
            return fg & ~inside
        ge, pe = edge(gt), edge(pred)
        overlay = image.copy()
        overlay[ge] = (0, 255, 0)
        overlay[pe] = (255, 0, 255)
        overlay[ge & pe] = (255, 255, 255)
        products = {'input.png': image, 'gt_mask_ids.png': gt, 'predicted_mask_ids.png': pred,
                    'valid_pixels.png': valid.astype(np.uint8) * 255,
                    'gt_color.png': gt_color, 'predicted_color.png': pred_color, 'overlay.png': overlay}
        for name, array in products.items():
            save_png_new(sample_dir / name, Image.fromarray(array))
            paths.append((sample_dir / name).relative_to(output).as_posix())
        y = row * 286
        sheet_draw.text((5, y + 2), sample_id, fill='black')
        for col, (title, value) in enumerate([('Input', image), ('GT', gt_color), ('Prediction', pred_color), ('GT green / pred magenta', overlay)]):
            sheet_draw.text((col * 256 + 5, y + 15), title, fill='black')
            sheet.paste(Image.fromarray(value), (col * 256, y + 30))
    y = len(visuals) * 286 + 5
    sheet_draw.text((5, y), 'MOCK TRAIN MEMORIZATION ONLY - NOT MODEL QUALITY / PRODUCTION EVIDENCE', fill='black')
    for i, name in enumerate(CLASSES):
        x, top = (i % 3) * 340 + 5, y + 22 + (i // 3) * 24
        sheet_draw.rectangle((x, top, x + 12, top + 12), fill=tuple(int(v) for v in PALETTE[i]))
        sheet_draw.text((x + 18, top), f'{i}: {name}', fill='black')
    save_png_new(output / 'contact_sheet.png', sheet)
    paths.append('contact_sheet.png')
    return paths


def write_curve(output, history):
    canvas = Image.new('RGB', (1100, 440), 'white')
    draw = ImageDraw.Draw(canvas)
    specs = [('Loss (TRAIN only)', [('eval_total', (40, 60, 220)), ('online_train_loss', (230, 100, 30))]),
             ('Foreground hard metrics (TRAIN only)', [('foreground_mean_dice', (0, 150, 60)), ('foreground_mean_iou', (180, 40, 160))])]
    for panel, (title, series) in enumerate(specs):
        left, top, width, height = 55 + panel * 545, 45, 470, 290
        ymax = max(1.0, max(float(row[key]) for row in history for key, _ in series if row.get(key) is not None))
        xmax = max(row['epoch'] for row in history) or 1
        draw.text((left, 15), title, fill='black')
        draw.line((left, top, left, top + height, left + width, top + height), fill='black', width=2)
        for tick in range(6):
            y = top + height * (1 - tick / 5)
            draw.line((left, y, left + width, y), fill=(225, 225, 225))
            draw.text((left - 40, y - 5), f'{ymax * tick / 5:.2f}', fill='black')
        for index, (key, color) in enumerate(series):
            points = [(left + row['epoch'] / xmax * width, top + height * (1 - row[key] / ymax))
                      for row in history if row.get(key) is not None]
            if len(points) >= 2:
                draw.line(points, fill=color, width=2)
            draw.text((left, 350 + index * 18), key, fill=color)
        draw.text((left + width - 100, top + height + 5), f'epoch {xmax}', fill='black')
    draw.text((30, 410), 'TINY TRAIN MEMORIZATION ONLY - no validation/test selection - NOT PRODUCTION EVIDENCE', fill='black')
    save_png_new(output / 'curves.png', canvas)


def memory():
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return {'allocated_bytes': torch.cuda.memory_allocated(), 'reserved_bytes': torch.cuda.memory_reserved(),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
        'device_free_bytes': free, 'device_total_bytes': total}


def run(version, config=TinyOverfitConfig()):
    if not torch.cuda.is_available() or '3050' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Reviewed RTX 3050 eager CUDA required, no CPU fallback')
    if torch.cuda.get_device_capability(0) != (8, 6):
        raise RuntimeError('Expected compute capability 8.6')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if memory()['device_free_bytes'] < 1024**3:
        raise RuntimeError('Less than 1 GiB free: stop safely, do not infer capacity')
    source = MockDatasetSource(ROOT / 'Data/Mock_Data')
    sample_ids = select_tiny_samples(source)
    dataset = TinyTrainDataset(source, sample_ids)
    selected = [{'sample_id': s.sample_id, 'fabric_id': s.fabric_id, 'class_id': 0 if s.label == 'normal' else CLASSES.index(s.binary_class_name),
        'class_name': s.binary_class_name or 'background', 'partition': s.split,
        'image_sha256': s.image_sha256, 'mask_sha256': s.mask_sha256,
        'source_id': s.source_id, 'source_sha256': s.source_sha256} for s, _ in dataset.records]
    output = new_directory(version)
    run_config = {**config_document(config), 'version': version, 'seed': 42, 'selected_samples': selected,
        'selection': 'ascending TRAIN sample_id, one first Good; first 3 taxonomy foreground IDs, alternating preferred sorted fabric IDs',
        'split_sha256': source.split_sha256, 'manifest_sha256': source.split['manifest']['sha256'],
        'source_inventory_sha256': source.split['source_inventory_sha256'],
        'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
        'cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
        'code_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in (
            'backend/app/ai/mock_tiny_overfit.py', 'scripts/run_mock_tiny_overfit.py',
            'backend/app/ai/mock_training_loop.py', 'backend/app/ai/segmentation_model.py')}}
    # Exclusive, immutable declaration exists BEFORE model initialization/training.
    json_new(output / 'run_config.json', run_config)
    print(json.dumps({'event': 'PREDECLARED', 'directory': str(output), 'selected': selected,
                      'criteria': asdict(config)}), flush=True)
    torch.cuda.empty_cache()
    cold = memory()
    with torch.no_grad():
        value = torch.ones((16, 16), device='cuda')
        product = value @ value
    del value, product
    torch.cuda.empty_cache()
    warm = memory()
    model = build_mock_baseline().to('cuda')
    criterion, optimizer = LoggedTinyLoss().to('cuda'), build_mock_optimizer(model)
    bn_before = {k: tensor_sha256(v) for k, v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
    initial, _ = evaluate_tiny_train(model, dataset, device='cuda')
    history = []
    initial_row = {'epoch': 0, 'online_train_loss': None, 'train_cross_entropy': None, 'train_dice_loss': None,
        'eval_total': initial['total'], 'eval_ce': initial['cross_entropy'], 'eval_dice_loss': initial['foreground_dice_loss'],
        'foreground_mean_dice': initial['metrics']['mean_dice'], 'foreground_mean_iou': initial['metrics']['mean_iou'],
        'per_class_recall': {k: v['recall'] for k, v in initial['metrics']['per_class'].items()},
        'per_class_dice': {k: v['dice'] for k, v in initial['metrics']['per_class'].items()},
        'learning_rates': [g['lr'] for g in optimizer.param_groups]}
    history.append(initial_row)
    streak, succeeded, failure, final, training_duration = 0, False, None, initial, 0.0
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        with (output / 'epochs.jsonl').open('x', encoding='utf-8') as stream:
            stream.write(json.dumps(initial_row, allow_nan=False) + '\n')
            stream.flush()
            for epoch in range(1, config.max_epochs + 1):
                train = train_tiny_epoch(model, dataset, criterion, optimizer, device='cuda', epoch=epoch)
                final, _ = evaluate_tiny_train(model, dataset, device='cuda')
                checks = overfit_checks(initial, final, config)
                streak = streak + 1 if checks['all_met'] else 0
                row = {'epoch': epoch, 'online_train_loss': train['loss'], 'train_cross_entropy': train['cross_entropy'],
                    'train_dice_loss': train['foreground_dice_loss'], 'eval_total': final['total'],
                    'eval_ce': final['cross_entropy'], 'eval_dice_loss': final['foreground_dice_loss'],
                    'foreground_mean_dice': final['metrics']['mean_dice'], 'foreground_mean_iou': final['metrics']['mean_iou'],
                    'per_class_recall': {k: v['recall'] for k, v in final['metrics']['per_class'].items()},
                    'per_class_dice': {k: v['dice'] for k, v in final['metrics']['per_class'].items()},
                    'learning_rates': [g['lr'] for g in optimizer.param_groups], 'checks': checks,
                    'optimizer_steps': train['optimizer_steps'],
                    'finite_gradient_parameter_tensors': train['finite_gradient_parameter_tensors'], 'criteria_streak': streak}
                history.append(row)
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                stream.flush()
                print(json.dumps({'event': 'EPOCH', 'epoch': epoch, 'loss': row['eval_total'],
                    'dice': row['foreground_mean_dice'], 'iou': row['foreground_mean_iou'], 'streak': streak}), flush=True)
                if streak >= config.consecutive_epochs:
                    succeeded = True
                    break
    except (RuntimeError, ValueError) as exc:
        failure = {'type': type(exc).__name__, 'message': str(exc)}
        succeeded = False
    finally:
        torch.cuda.synchronize()
        training_duration = time.perf_counter() - start
    measured = memory()
    bn_unchanged = all(tensor_sha256(v) == bn_before[k] for k, v in model.state_dict().items() if k in bn_before)
    if not bn_unchanged:
        succeeded, failure = False, {'type': 'FrozenBatchNormViolation', 'message': 'Encoder BN running state changed'}
    visual_paths = []
    if failure is None:
        final, visuals = evaluate_tiny_train(model, dataset, device='cuda', include_predictions=True)
        visual_paths = write_visuals(output, visuals)
        del visuals
    write_curve(output, history)
    result = {'phase': 5, 'label': 'MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT', 'disclaimer': 'NOT PRODUCTION EVIDENCE',
        'software_training_sanity_only': True, 'version': version, 'selected_samples': selected,
        'config': run_config, 'initial': initial, 'final': final, 'history': history,
        'epochs_used': history[-1]['epoch'], 'optimizer_steps': sum(r.get('optimizer_steps', 0) for r in history),
        'early_stopped': succeeded, 'overfit_succeeded': succeeded, 'failure': failure,
        'training_duration_seconds_including_in_sample_evaluation': training_duration,
        'vram_cold': cold, 'vram_warm_baseline': warm, 'vram_training_window': measured,
        'frozen_batchnorm_state_unchanged': bn_unchanged,
        'last_checks': overfit_checks(initial, final, config), 'visual_artifacts': visual_paths,
        'checkpoint_saved': False, 'production_candidate_created': False,
        'validation_used_for_selection': False, 'test_used_for_selection': False,
        'full_training_started': False, 'phase6_started': False, 'amp_enabled': False, 'fp16_enabled': False}
    refs = [weakref.ref(v) for v in model.parameters()]
    refs += [weakref.ref(v) for state in optimizer.state.values() for v in state.values() if isinstance(v, torch.Tensor)]
    del optimizer, model, criterion
    gc.collect()
    torch.cuda.empty_cache()
    result['model_optimizer_references_released'] = all(ref() is None for ref in refs)
    result['vram_after_cleanup'] = memory()
    result['cleanup_to_warm_baseline'] = result['vram_after_cleanup']['allocated_bytes'] == warm['allocated_bytes']
    if not result['model_optimizer_references_released'] or not result['cleanup_to_warm_baseline']:
        result['overfit_succeeded'] = False
        result['failure'] = {'type': 'CleanupFailure', 'message': 'Live tensor references or CUDA allocation retained'}
    json_new(output / 'result.json', result)
    print(json.dumps({'event': 'COMPLETE', 'result_path': str(output / 'result.json'),
        'overfit_succeeded': result['overfit_succeeded'], 'epochs': result['epochs_used'],
        'failure': result['failure']}), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True, help='NEW exclusive development version directory label')
    parser.add_argument('--max-epochs', type=int, default=100, help='Bound 1..100, no indefinite training')
    args = parser.parse_args()
    run(args.version, TinyOverfitConfig(max_epochs=args.max_epochs))

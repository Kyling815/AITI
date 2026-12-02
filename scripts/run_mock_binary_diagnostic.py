"""Phase 5C ONLY: one bounded binary TRAIN localization experiment, no candidate."""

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

from backend.app.ai.mock_binary_diagnostic import (
    BinaryCriteria, BinaryMaskedLoss, build_binary_baseline, build_binary_optimizer,
    assert_binary_dataset, train_binary_epoch, evaluate_binary_tiny, binary_checks,
    advance_binary_gate, recommendation,
)
from backend.app.ai.mock_model_baseline import build_mock_baseline, parameter_summary, tensor_sha256
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from backend.app.services.mock_dataset_audit import is_link
from scripts.run_mock_tiny_diagnostics import ORIGINAL, verify_reference
from scripts.run_mock_tiny_overfit import json_new, save_png_new, memory, write_curve

DEV_ROOT = ROOT / 'docs/training/development/mock_phase_5c'
SNAPSHOTS = (0, 10, 25, 50, 75, 100)


def new_directory(version):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', version):
        raise ValueError('Safe NEW Phase 5C version required')
    for path in (DEV_ROOT, *DEV_ROOT.parents):
        if path.exists() and is_link(path):
            raise ValueError('No links/junctions in binary artifact destination')
    DEV_ROOT.mkdir(parents=True, exist_ok=True)
    directory = DEV_ROOT / version
    directory.mkdir(exist_ok=False)
    return directory


def write_probability_maps(output, epoch, maps, rows):
    """Scientific visualizations ONLY. Never serialize remapped training masks."""
    path = output / f'epoch_{epoch:03d}'
    path.mkdir(exist_ok=False)
    json_new(path / 'samples.json', rows)
    sheet = Image.new('RGB', (1024, 4 * 286 + 45), 'white')
    draw = ImageDraw.Draw(sheet)
    for row_index, item in enumerate(maps):
        sample_path = path / item['sample_id']
        sample_path.mkdir(exist_ok=False)
        valid = item['valid'].numpy()
        image = np.round(item['image'].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        truth, predicted = item['target'].numpy() > 0, item['prediction'].numpy() > 0
        def outline(mask):
            mask = mask & valid
            interior = mask.copy()
            interior[1:] &= mask[:-1]
            interior[:-1] &= mask[1:]
            interior[:, 1:] &= mask[:, :-1]
            interior[:, :-1] &= mask[:, 1:]
            return mask & ~interior
        gt_outline = image.copy()
        gt_outline[outline(truth)] = (0, 255, 0)
        overlay = gt_outline.copy()
        overlay[outline(predicted)] = (255, 0, 255)
        overlay[outline(truth) & outline(predicted)] = (255, 255, 255)
        probability = item['foreground_probability'].numpy().copy().astype(np.float32)
        if probability.shape != (256, 256) or not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
            raise ValueError('Finite probability map in [0,1] required')
        probability[~valid] = 0  # Padding ignored, not measured as background confidence.
        with (sample_path / 'foreground_probability.npy').open('xb') as stream:
            np.save(stream, probability, allow_pickle=False)
        gray = np.round(probability * 255).astype(np.uint8)
        gray[~valid] = 100
        save_png_new(sample_path / 'foreground_probability.png', Image.fromarray(gray))
        save_png_new(sample_path / 'prediction_overlay.png', Image.fromarray(overlay))
        y = row_index * 286
        draw.text((4, y), f'epoch {epoch}: {item["sample_id"]}', fill='black')
        for column, (title, panel) in enumerate((('Input', image), ('GT outline (RAM mapping)', gt_outline),
                ('P(any defect), fixed [0,1]', gray), ('GT green / pred magenta', overlay))):
            draw.text((column * 256 + 4, y + 15), title, fill='black')
            sheet.paste(Image.fromarray(panel).convert('RGB'), (column * 256, y + 30))
    draw.text((4, 4 * 286 + 5), 'BINARY DIAGNOSTIC ONLY - NOT A CANDIDATE. No remapped training masks saved.', fill='black')
    draw.text((4, 4 * 286 + 23), 'Padding gray/ignored. Raw probability NPY padding=0. Argmax decision; no tuned threshold.', fill='black')
    save_png_new(path / 'contact_sheet.png', sheet)


def epoch_row(epoch, summary, train, checks, streak):
    return {'epoch': epoch, 'eval_total': summary['total'], 'eval_ce': summary['cross_entropy'],
        'eval_dice_loss': summary['foreground_dice_loss'], 'online_train_loss': train['total'] if train else None,
        'train_ce': train['cross_entropy'] if train else None, 'train_dice_loss': train['foreground_dice_loss'] if train else None,
        'foreground_mean_dice': summary['metrics']['foreground_dice'],
        'foreground_mean_iou': summary['metrics']['foreground_iou'],
        'foreground_recall': summary['metrics']['foreground_recall'],
        'confusion_matrix': summary['metrics']['confusion_matrix'],
        'good_foreground_fraction': next(r['predicted_foreground_fraction'] for r in summary['per_image'] if r['is_good']),
        'per_image': summary['per_image'], 'checks': checks, 'criteria_streak': streak,
        'optimizer_steps': train['optimizer_steps'] if train else 0,
        'finite_gradient_parameter_tensors': train['finite_gradient_parameter_tensors'] if train else None,
        'learning_rates': [3e-5, 3e-4]}


def run(version):
    if (not torch.cuda.is_available() or '3050' not in torch.cuda.get_device_name(0)
            or torch.cuda.get_device_capability(0) != (8, 6)):
        raise RuntimeError('Reviewed RTX 3050 eager CUDA 8.6 required, no fallback')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if memory()['device_free_bytes'] < 1024**3:
        raise RuntimeError('Less than 1 GiB GPU free; stop safely')
    reference = json.loads(ORIGINAL.read_text(encoding='utf-8'))
    dataset = verify_reference(reference, MockDatasetSource(ROOT / 'Data/Mock_Data'))
    assert_binary_dataset(dataset)
    criteria = BinaryCriteria()
    output = new_directory(version)
    metadata = {'phase': '5C', 'version': version, 'seed': 42, 'input_size': 256, 'batch_size': 1, 'precision': 'FP32',
        'task': 'DIAGNOSTIC BINARY LOCALIZATION ONLY', 'taxonomy': ['background', 'any_defect'], 'output_channels': 2,
        'label_mapping': '0->0; original classes 1..8->1 in RAM ONLY after unchanged loader preprocessing/seal',
        'source_masks_modified': False, 'remapped_training_masks_serialized': False,
        'encoder': 'Independent ResNet18 ImageNet1K_V1', 'decoder_channels': [128, 64, 32, 16, 16],
        'optimizer': 'AdamW', 'encoder_lr': 3e-5, 'decoder_lr': 3e-4, 'weight_decay': 0.01,
        'loss': '0.5 unweighted two-class CrossEntropy + 0.5 GT-present foreground soft Dice',
        'class_weights': None, 'augmentation': False, 'scheduler': None, 'focal_loss': False, 'amp': False, 'fp16': False,
        'tf32': False, 'criteria_declared_before_training': asdict(criteria),
        'decision_rule': 'Argmax raw two-class logits; ties choose background; no threshold tuning',
        'metric_aggregation': 'Pooled valid-pixel foreground Dice/IoU over four TRAIN images + each NG Dice guard',
        'good_policy': 'Good-only soft Dice loss=graph-connected zero; absent-in-both hard FG Dice/IoU=null, never one',
        'normalization': 'RGB float32 [0,1]; ImageNet mean/std exactly once inside unchanged model forward',
        'selected_samples': reference['selected_samples'],
        'manifest_sha256': dataset.source.split['manifest']['sha256'], 'split_sha256': dataset.source.split_sha256,
        'source_inventory_sha256': dataset.source.split['source_inventory_sha256'],
        'original_result_sha256': hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),
        'original_approved_source_sha256': reference['config']['code_sha256'],
        'new_code_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in (
            'backend/app/ai/mock_binary_diagnostic.py', 'scripts/run_mock_binary_diagnostic.py')},
        'snapshot_epochs': list(SNAPSHOTS), 'early_stop_snapshot': True,
        'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__), 'cuda_runtime': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0), 'production_candidate_created': False, 'registered': False, 'phase6_started': False}
    json_new(output / 'run_config.json', metadata)
    print(json.dumps({'event': 'PREDECLARED', 'directory': str(output), 'criteria': asdict(criteria)}), flush=True)
    with torch.no_grad():
        value = torch.ones((16, 16), device='cuda')
        product = value @ value
    del value, product
    torch.cuda.empty_cache()
    warm = memory()
    model, nine = build_binary_baseline(), build_mock_baseline(seed=42)
    nine_state = nine.state_dict()
    common_match = all(torch.equal(v, nine_state[k]) for k, v in model.state_dict().items() if not k.startswith('head.'))
    independent = not ({p.data_ptr() for p in model.parameters()} & {p.data_ptr() for p in nine.parameters()})
    del nine_state, nine
    if not common_match or not independent:
        raise ValueError('Encoder/decoder initialization or storage independence diverged')
    counts = parameter_summary(model)
    model = model.to('cuda')
    optimizer, criterion = build_binary_optimizer(model), BinaryMaskedLoss()
    bn_before = {k: tensor_sha256(v) for k, v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
    initial, maps = evaluate_binary_tiny(model, dataset, device='cuda', epoch=0, capture_maps=True)
    write_probability_maps(output, 0, maps, initial['per_image'])
    del maps
    history, streak, succeeded, final, saved_epochs = [], 0, False, initial, [0]
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        with (output / 'epochs.jsonl').open('x', encoding='utf-8') as epochs, \
             (output / 'sample_diagnostics.jsonl').open('x', encoding='utf-8') as samples:
            for epoch in range(criteria.max_epochs + 1):
                train = None
                if epoch:
                    train = train_binary_epoch(model, dataset, criterion, optimizer, device='cuda', epoch=epoch)
                    final, maps = evaluate_binary_tiny(model, dataset, device='cuda', epoch=epoch, capture_maps=epoch in SNAPSHOTS)
                    if epoch in SNAPSHOTS:
                        write_probability_maps(output, epoch, maps, final['per_image'])
                        saved_epochs.append(epoch)
                    del maps
                checks = binary_checks(final, gradients_finite=train is not None and train['finite_gradient_parameter_tensors'] == 92)
                streak, succeeded = advance_binary_gate(streak, checks, epoch=epoch)
                row = epoch_row(epoch, final, train, checks, streak)
                history.append(row)
                epochs.write(json.dumps(row, allow_nan=False) + '\n')
                for item in final['per_image']:
                    samples.write(json.dumps(item, allow_nan=False) + '\n')
                epochs.flush()
                samples.flush()
                print(json.dumps({'event': 'EPOCH', 'epoch': epoch, 'loss': row['eval_total'],
                    'dice': row['foreground_mean_dice'], 'iou': row['foreground_mean_iou'], 'streak': streak}), flush=True)
                if succeeded:
                    break
        torch.cuda.synchronize()
        duration, measured = time.perf_counter() - start, memory()
        bn_unchanged = all(tensor_sha256(v) == bn_before[k] for k, v in model.state_dict().items() if k in bn_before)
        if not bn_unchanged:
            raise ValueError('Frozen BN running state changed')
        repeated, maps = evaluate_binary_tiny(model, dataset, device='cuda', epoch=history[-1]['epoch'], capture_maps=True)
        if repeated != final:
            raise ValueError('Final deterministic evaluation failed')
        if history[-1]['epoch'] not in saved_epochs:
            write_probability_maps(output, history[-1]['epoch'], maps, final['per_image'])
            saved_epochs.append(history[-1]['epoch'])
        del maps
        write_curve(output, history)
        result = {'phase': '5C', 'version': version, 'label': 'MOCK / SYNTHETIC DEVELOPMENT — NOT PRODUCTION EVIDENCE',
            'config': metadata, 'initial': initial, 'final': final, 'history': history,
            'epochs_used': history[-1]['epoch'], 'optimizer_steps': sum(r['optimizer_steps'] for r in history),
            'overfit_succeeded': succeeded, 'epochs_to_success': history[-1]['epoch'] if succeeded else None,
            'recommendation': recommendation(succeeded=succeeded), 'last_checks': history[-1]['checks'],
            'probability_map_epochs': saved_epochs, 'parameter_summary': counts,
            'initial_encoder_decoder_equal_to_nine_class_seed42': common_match,
            'independent_parameter_storage_from_nine_class': independent,
            'frozen_batchnorm_state_unchanged': bn_unchanged, 'deterministic_final_evaluation': True,
            'duration_seconds_train_eval_logging_snapshots': duration,
            'vram_warm_baseline': warm, 'vram_training_window': measured,
            'checkpoint_saved': False, 'production_candidate_created': False, 'registered': False,
            'validation_test_used_for_experiment': False, 'phase6_started': False,
            'amp_enabled': False, 'fp16_enabled': False, 'failure': None}
    except Exception as exc:
        json_new(output / 'failure.json', {'type': type(exc).__name__, 'message': str(exc),
            'recommendation': recommendation(succeeded=False, failure=True), 'phase6_started': False})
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
        raise ValueError('CUDA cleanup failed; no successful result permitted')
    json_new(output / 'result.json', result)
    print(json.dumps({'event': 'COMPLETE', 'recommendation': result['recommendation'], 'result': str(output / 'result.json')}), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True, help='NEW exclusive development version directory')
    args = parser.parse_args()
    run(args.version)

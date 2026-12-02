"""Phase 5F: exact Phase5E replay, fidelity first, THEN non-mutating diagnostics."""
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

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

from backend.app.ai.mock_binary_diagnostic import (
    BinaryCriteria, assert_binary_dataset, build_binary_baseline, build_binary_optimizer,
    binary_checks, advance_binary_gate,
)
from backend.app.ai.mock_binary_dice_retry import DiceHeavyLoss, train_dice_heavy_epoch, evaluate_dice_heavy_tiny
from backend.app.ai.mock_decoder_head_diagnostics import (
    EPOCHS, ATOL, RTOL, REPORT_E, REPORT_E_SHA256, RUN_E, MISMATCH,
    ReplayMismatch, compare_tree, require_fidelity, inspect_sample, save_checkpoint,
    load_checkpoint, state_digest,
)
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from backend.app.services.mock_dataset_audit import is_link
from scripts.run_mock_tiny_diagnostics import ORIGINAL, verify_reference
from scripts.run_mock_binary_diagnostic import epoch_row, write_probability_maps
from scripts.run_mock_tiny_overfit import json_new, memory, write_curve

DEV_ROOT = ROOT / 'docs/training/development/mock_phase_5f'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def new_directory(version):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', version):
        raise ValueError('Safe NEW diagnostic version required')
    for p in (DEV_ROOT, *DEV_ROOT.parents):
        if p.exists() and is_link(p):
            raise ValueError('No links in diagnostic destination')
    if shutil.disk_usage(ROOT).free < 2 * 1024**3:
        raise RuntimeError('At least 2 GiB free required')
    DEV_ROOT.mkdir(parents=True, exist_ok=True)
    output = DEV_ROOT / version
    output.mkdir(exist_ok=False)
    return output


def authenticated_reference():
    if sha(ROOT / REPORT_E) != REPORT_E_SHA256:
        raise ReplayMismatch('Approved Phase5E report anchor changed')
    report = json.loads((ROOT / REPORT_E).read_text(encoding='utf-8'))
    for item in report['artifacts']:
        path = ROOT / item['path']
        if not path.resolve().is_relative_to((ROOT / RUN_E).resolve()) or sha(path) != item['sha256'] or path.stat().st_size != item['bytes']:
            raise ReplayMismatch('Phase5E artifact changed: ' + item['path'])
    for item in report['source_code'] + report['integrity']['old_python_source_inventory']:
        if sha(ROOT / item['path']) != item['sha256']:
            raise ReplayMismatch('Approved existing source changed: ' + item['path'])
    reference = json.loads((ROOT / RUN_E / 'result.json').read_text(encoding='utf-8'))
    if (reference['config'] != report['configuration'] or reference['epochs_used'] != 100
            or reference['optimizer_steps'] != 400 or reference['overfit_succeeded']
            or tuple(reference['probability_map_epochs']) != EPOCHS):
        raise ReplayMismatch('Exact approved failed Phase5E required')
    return reference


def compare_maps(maps, epoch):
    maximum = 0.
    bitwise = True
    for item in maps:
        old = np.load(ROOT / RUN_E / f'epoch_{epoch:03d}' / item['sample_id'] / 'foreground_probability.npy', allow_pickle=False)
        valid = item['valid'].numpy()
        actual = item['foreground_probability'].numpy()
        if not np.allclose(actual[valid], old[valid], atol=ATOL, rtol=RTOL):
            raise ReplayMismatch(f'Epoch {epoch} probability map differs: ' + item['sample_id'])
        maximum = max(maximum, float(np.abs(actual[valid] - old[valid]).max()))
        bitwise = bitwise and np.array_equal(actual[valid], old[valid])
    return {'epoch': epoch, 'max_abs_error': maximum, 'bitwise_equal': bitwise,
        'absolute_tolerance': ATOL, 'relative_tolerance': RTOL}


def run(version):
    if not torch.cuda.is_available() or '3050' not in torch.cuda.get_device_name(0) or torch.cuda.get_device_capability(0) != (8, 6):
        raise RuntimeError('Approved eager RTX3050 CUDA environment required; no fallback')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if memory()['device_free_bytes'] < 1024**3:
        raise RuntimeError('Less than 1 GiB VRAM free')
    reference = authenticated_reference()
    old = json.loads(ORIGINAL.read_text(encoding='utf-8'))
    dataset = verify_reference(old, MockDatasetSource(ROOT / 'Data/Mock_Data'))
    assert_binary_dataset(dataset)
    criteria = BinaryCriteria()
    compare_tree(reference['config']['criteria_declared_before_training'], vars(criteria), path='criteria')
    config = reference['config']
    for key, value in {'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
            'cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
            'manifest_sha256': dataset.source.split['manifest']['sha256'], 'split_sha256': dataset.source.split_sha256}.items():
        if config[key] != value:
            raise ReplayMismatch('Replay environment/provenance changed: ' + key)
    output = new_directory(version)
    metadata = {'phase': '5F', 'version': version, 'configuration': config,
        'training_changes': [], 'snapshot_epochs': list(EPOCHS),
        'absolute_tolerance': ATOL, 'relative_tolerance': RTOL,
        'exact_checks': 'IDs, counts, confusion, order, flags, nulls; floats abs(a-b)<=1e-6+1e-5*abs(reference)',
        'report_e_anchor_sha256': REPORT_E_SHA256,
        'analysis_policy': 'NO gradient interpretation until all 101 replay epoch rows and six probability-map snapshots pass fidelity',
        'checkpoint_policy': 'Model state only, NOT resumable; release_eligible=false, production_candidate=false, diagnostic_only=true',
        'source_sha256': {p: sha(ROOT / p) for p in ('backend/app/ai/mock_decoder_head_diagnostics.py', 'scripts/run_mock_decoder_head_diagnostics.py')},
        'classification_policy': 'Evidence for A/B/C/D/E/F is observational, graded; no unique causal claim without intervention',
        'production_candidate': False, 'release_eligible': False, 'diagnostic_only': True, 'phase6_started': False}
    json_new(output / 'run_config.json', metadata)
    print(json.dumps({'event': 'PREDECLARED', 'phase': '5F', 'version': version, 'atol': ATOL, 'rtol': RTOL}), flush=True)
    with torch.no_grad():
        x = torch.ones((16, 16), device='cuda')
        y = x @ x
    del x, y
    torch.cuda.empty_cache()
    warm = memory()
    model = build_binary_baseline().to('cuda')
    optimizer, criterion = build_binary_optimizer(model), DiceHeavyLoss()
    bn = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
    initial, maps = evaluate_dice_heavy_tiny(model, dataset, device='cuda', epoch=0, capture_maps=True)
    history, fidelity_maps, streak = [], [], 0
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        with (output / 'epochs.jsonl').open('x', encoding='utf-8') as trace:
            final = initial
            for epoch in range(101):
                train = None
                if epoch:
                    train = train_dice_heavy_epoch(model, dataset, criterion, optimizer, device='cuda', epoch=epoch)
                    final, maps = evaluate_dice_heavy_tiny(model, dataset, device='cuda', epoch=epoch, capture_maps=epoch in EPOCHS)
                checks = binary_checks(final, gradients_finite=train is not None and train['finite_gradient_parameter_tensors'] == 92)
                streak, succeeded = advance_binary_gate(streak, checks, epoch=epoch)
                row = epoch_row(epoch, final, train, checks, streak)
                row['sample_order'] = train['sample_order'] if train else None
                compare_tree(row, reference['history'][epoch], path=f'epoch{epoch}')
                if epoch in EPOCHS:
                    fidelity_maps.append(compare_maps(maps, epoch))
                    write_probability_maps(output, epoch, maps, final['per_image'])
                    save_checkpoint(output / f'epoch_{epoch:03d}' / 'diagnostic_state.pt',
                        model, epoch=epoch, metadata=metadata)
                del maps
                history.append(row)
                trace.write(json.dumps(row, allow_nan=False) + '\n')
                trace.flush()
                print(json.dumps({'event': 'REPLAY_EPOCH', 'epoch': epoch, 'matched': True,
                    'dice': row['foreground_mean_dice'], 'iou': row['foreground_mean_iou']}), flush=True)
                if succeeded:
                    raise ReplayMismatch('Replay passed gate unlike immutable failed Phase5E')
        compare_tree(final, reference['final'], path='final')
        if any(not torch.equal(v.detach().cpu(), bn[k]) for k, v in model.state_dict().items() if k in bn):
            raise ReplayMismatch('Frozen BN changed')
        duration = time.perf_counter() - start
        measured = memory()
        fidelity = {'status': 'PASS', 'epochs_verified': len(history), 'optimizer_steps': sum(x['optimizer_steps'] for x in history),
            'snapshot_maps': fidelity_maps, 'final_summary_matches': True,
            'absolute_tolerance': ATOL, 'relative_tolerance': RTOL,
            'all_epoch_summaries_bitwise_equal': history == reference['history'],
            'frozen_batchnorm_unchanged': True, 'gradient_diagnostics_performed_before_pass': False}
        require_fidelity(fidelity)
        json_new(output / 'replay_fidelity.json', fidelity)
        write_curve(output, history)
        replay = {'initial': initial, 'final': final, 'fidelity': fidelity,
            'duration_seconds_replay_train_eval_logging_snapshots': duration,
            'vram_warm_baseline': warm, 'vram_replay': measured}
        json_new(output / 'replay_result.json', replay)
    except ReplayMismatch as exc:
        json_new(output / 'failure.json', {'classification': MISMATCH, 'reason': str(exc),
            'gradient_interpretation_permitted': False, 'diagnostics_executed': False, 'phase6_started': False})
        raise
    del model, optimizer, criterion
    gc.collect()
    torch.cuda.empty_cache()
    model = build_binary_baseline().to('cuda')
    diagnostic_rows = []
    torch.cuda.reset_peak_memory_stats()
    analysis_start = time.perf_counter()
    try:
        for epoch in EPOCHS:
            load_checkpoint(output / f'epoch_{epoch:03d}' / 'diagnostic_state.pt', model, epoch=epoch)
            before = state_digest(model)
            # Checkpoint-restored probabilities/components must also agree before gradient inspection.
            summary, maps = evaluate_dice_heavy_tiny(model, dataset, device='cuda', epoch=epoch, capture_maps=True)
            compare_tree(summary, dict(
                total=history[epoch]['eval_total'], cross_entropy=history[epoch]['eval_ce'],
                foreground_dice_loss=history[epoch]['eval_dice_loss'],
                metrics=summary['metrics'], per_image=history[epoch]['per_image']), path=f'checkpoint{epoch}')
            compare_maps(maps, epoch)
            del maps
            rows = []
            for raw in DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0):
                is_ng = not bool(raw['is_good'][0])
                row, logits = inspect_sample(model, raw, split_sha256=dataset.source.split_sha256,
                    device='cuda', epoch=epoch, fidelity=fidelity, gradients=is_ng)
                path = output / f'epoch_{epoch:03d}' / row['sample_id'] / 'raw_logits.npy'
                with path.open('xb') as stream:
                    np.save(stream, logits, allow_pickle=False)
                row['raw_logits_artifact'] = path.relative_to(ROOT).as_posix()
                rows.append(row)
                print(json.dumps({'event': 'DIAGNOSTIC', 'epoch': epoch, 'sample_id': row['sample_id'], 'gradients': is_ng, 'non_mutating': True}), flush=True)
                del logits
            if state_digest(model) != before:
                raise ValueError('Snapshot analysis changed checkpoint weights')
            diagnostic_rows.extend(rows)
            json_new(output / f'epoch_{epoch:03d}' / 'decoder_head_diagnostics.json', rows)
        result = {'phase': '5F', 'version': version, 'replay': replay, 'diagnostics': diagnostic_rows,
            'duration_seconds_diagnostics': time.perf_counter() - analysis_start,
            'vram_diagnostics': memory(), 'diagnostic_optimizer_updates': 0,
            'diagnostic_samples': len(diagnostic_rows), 'ng_gradient_decompositions': sum(not x['is_good'] for x in diagnostic_rows),
            'actual_raw_logits_captured': True, 'phase6_started': False, 'registered': False,
            'release_eligible': False, 'production_candidate': False, 'diagnostic_only': True}
    except ReplayMismatch as exc:
        json_new(output / 'failure.json', {'classification': MISMATCH, 'reason': str(exc),
            'gradient_interpretation_permitted': False, 'phase6_started': False})
        raise
    del model
    gc.collect()
    torch.cuda.empty_cache()
    result['vram_after_cleanup'] = memory()
    result['cleanup_to_warm_baseline'] = result['vram_after_cleanup']['allocated_bytes'] == warm['allocated_bytes']
    if not result['cleanup_to_warm_baseline']:
        raise ValueError('Diagnostic GPU cleanup failed')
    json_new(output / 'result.json', result)
    print(json.dumps({'event': 'COMPLETE', 'phase': '5F', 'fidelity': 'PASS', 'diagnostic_rows': len(diagnostic_rows), 'optimizer_updates_diagnostics': 0}), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True, help='NEW exclusive diagnostic version')
    run(parser.parse_args().version)


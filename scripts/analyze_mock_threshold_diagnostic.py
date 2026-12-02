"""Phase 5D offline saved-map diagnostic ONLY. No model/training dependencies."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw

from backend.app.ai.mock_threshold_diagnostic import (
    EPOCHS, THRESHOLDS, VISUAL_THRESHOLDS, REPORT_C_SHA256, CLASSIFICATION_RULE,
    safe_path, load_phase5c, sweep, probability_distributions, describe,
)

DEV_ROOT = ROOT / 'docs/training/development/mock_phase_5d'


def json_new(path, payload):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def new_directory(version):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', version):
        raise ValueError('Safe NEW offline diagnostic version required')
    safe_path(DEV_ROOT.parent, DEV_ROOT.name + '/' + version)
    DEV_ROOT.mkdir(parents=True, exist_ok=True)
    directory = DEV_ROOT / version
    directory.mkdir(exist_ok=False)
    return directory


def write_visuals(directory, inputs, probabilities, threshold):
    if threshold not in VISUAL_THRESHOLDS:
        raise ValueError('Only preselected fixed visual thresholds allowed')
    sheet = Image.new('RGB', (1280, 4 * 286 + 55), 'white')
    draw = ImageDraw.Draw(sheet)
    for index, (item, value) in enumerate(zip(inputs, probabilities)):
        valid, target, image = item['valid'], item['target'], item['image']
        prediction = (value.astype(np.float64) > float(threshold)) & valid
        gt = np.zeros((256, 256, 3), dtype=np.uint8)
        gt[target & valid] = (0, 255, 0)
        pred = np.zeros_like(gt)
        pred[prediction] = (255, 0, 255)
        gt[~valid], pred[~valid] = 100, 100
        probability = np.round(value.astype(np.float64) * 255).astype(np.uint8)
        probability[~valid] = 100
        def edge(mask):
            mask = mask & valid
            interior = mask.copy()
            interior[1:] &= mask[:-1]
            interior[:-1] &= mask[1:]
            interior[:, 1:] &= mask[:, :-1]
            interior[:, :-1] &= mask[:, 1:]
            return mask & ~interior
        gt_edge, pred_edge = edge(target), edge(prediction)
        overlay = image.copy()
        overlay[prediction] = np.round(0.65 * overlay[prediction] + 0.35 * np.array([255, 0, 255])).astype(np.uint8)
        overlay[gt_edge], overlay[pred_edge] = (0, 255, 0), (255, 0, 255)
        overlay[gt_edge & pred_edge] = (255, 255, 255)
        y = index * 286
        draw.text((4, y), f'{item["sample_id"]}: fixed threshold {threshold:.2f}', fill='black')
        panels = [('Input', image), ('GT (RAM binary mapping)', gt), ('P(defect), fixed [0,1]', probability),
            (f'Prediction: P>{threshold:.2f}', pred), ('GT green / pred magenta', overlay)]
        for column, (title, panel) in enumerate(panels):
            draw.text((column * 256 + 4, y + 15), title, fill='black')
            sheet.paste(Image.fromarray(panel).convert('RGB'), (column * 256, y + 30))
    draw.text((4, 4 * 286 + 5), 'OFFLINE DIAGNOSTIC ONLY - NOT RUNTIME/PRODUCTION THRESHOLDS. Original Phase5C argmax gate remains FAILED.', fill='black')
    draw.text((4, 4 * 286 + 23), 'Padding gray/ignored. No source masks modified; no model/optimizer/weights instantiated.', fill='black')
    name = f'threshold_{threshold:.2f}'.replace('.', 'p') + '.png'
    with (directory / name).open('xb') as stream:
        sheet.save(stream, format='PNG')
    return name


def run(version):
    start = time.perf_counter()
    source = load_phase5c(ROOT)  # All source artifacts authenticated before sweeps.
    output = new_directory(version)
    metadata = {'phase': '5D', 'version': version, 'label': 'OFFLINE MOCK DIAGNOSTIC — NOT PRODUCTION EVIDENCE',
        'thresholds_predeclared': list(THRESHOLDS), 'visual_thresholds_predeclared': list(VISUAL_THRESHOLDS),
        'snapshot_epochs': list(EPOCHS), 'primary_epoch': 100,
        'comparison': 'float64(stored FP32 probability) > nominal fixed threshold; strict >, ties background',
        'classification_rule_predeclared': CLASSIFICATION_RULE,
        'report_c_anchor_sha256': REPORT_C_SHA256, 'source_integrity': source['integrity'],
        'raw_logits_available': False, 'adaptive_search': False, 'training_allowed': False,
        'runtime_config_changed': False, 'phase5e_started': False, 'phase6_started': False,
        'code_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in (
            'backend/app/ai/mock_threshold_diagnostic.py', 'scripts/analyze_mock_threshold_diagnostic.py')}}
    json_new(output / 'run_config.json', metadata)
    all_epochs = []
    for epoch in EPOCHS:
        tables = sweep(source['inputs'], source['maps'][epoch])
        distributions = probability_distributions(source['inputs'], source['maps'][epoch])
        description = describe(tables, distributions)
        all_epochs.append({'epoch': epoch, 'fixed_threshold_table': tables,
            'distributions': distributions, 'description': description})
    primary = next(row for row in all_epochs if row['epoch'] == 100)
    visual_names = [write_visuals(output, source['inputs'], source['maps'][100], t) for t in VISUAL_THRESHOLDS]
    result = {'phase': '5D', 'version': version, 'metadata': metadata, 'primary_epoch': 100,
        'classification': primary['description']['classification'], 'epochs': all_epochs,
        'source_sample_ids': [i['sample_id'] for i in source['inputs']],
        'visuals': visual_names, 'operation_counts': {'models_instantiated': 0, 'backward_calls': 0,
            'optimizers_created': 0, 'optimizer_steps': 0},
        'tensor_framework_imported': any(name == 'torch' or name.startswith('torch.') for name in sys.modules),
        'original_phase5c_gate': 'FAILED — IMMUTABLE', 'runtime_threshold_approved': False,
        'production_candidate_created': False, 'registered': False,
        'phase5e_started': False, 'phase6_started': False,
        'duration_seconds_including_integrity_sweeps_visuals': time.perf_counter() - start}
    if result['tensor_framework_imported']:
        raise RuntimeError('Offline process unexpectedly imported tensor framework')
    json_new(output / 'result.json', result)
    print(json.dumps({'result': str(output / 'result.json'), 'classification': result['classification'],
        'fixed_sweep_rows': sum(len(x['fixed_threshold_table']) for x in all_epochs),
        'training_operations': 0, 'phase6_started': False}), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True, help='NEW exclusive analysis directory')
    args = parser.parse_args()
    run(args.version)

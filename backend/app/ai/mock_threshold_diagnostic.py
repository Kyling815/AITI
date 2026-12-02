"""Phase 5D offline NumPy/Pillow analysis. No tensor framework/model/trainer imports.

Only saved FP32 Phase 5C maps and the four pinned TRAIN image/mask identities.
All thresholds are fixed, descriptive, and NEVER exported to runtime config.
"""

import csv
import hashlib
import json
from pathlib import Path
import stat

import numpy as np
from PIL import Image

PHASE_C = 'docs/training/development/mock_phase_5c/20261019_binary_v1'
REPORT_C = 'docs/training/mock_phase_5c_binary_overfit_report.json'
REPORT_C_SHA256 = '5801435c36aedb642b12304af6e6dbc82e7e36ce877b324942098f092f2f98f5'
IDS = ('fabric_001_01c8405588fe8435ecc0', 'fabric_001_0ca688aa0f42449a856c',
    'fabric_002_0ba5234adee2e8dfdbea', 'fabric_001_53791037d53d03429a13')
EPOCHS = (0, 10, 25, 50, 75, 100)
THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.42, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49, 0.50)
VISUAL_THRESHOLDS = (0.30, 0.40, 0.45, 0.50)
STRONG = 'A. LOCALIZATION SIGNAL STRONG — HARD DECISION MARGIN IS PRIMARY ISSUE'
PARTIAL = 'B. LOCALIZATION SIGNAL PARTIAL — BOTH MARGIN AND SPATIAL QUALITY ARE ISSUES'
WEAK = 'C. LOCALIZATION SIGNAL WEAK — LOSS / REPRESENTATION INVESTIGATION REQUIRED'
INCONCLUSIVE = 'D. INCONCLUSIVE'
CLASSIFICATION_RULE = (
    'Descriptive ONLY. A: a common fixed sub-0.5 threshold reaches the original '
    'Phase5C spatial reference (pooled Dice>=0.90, IoU>=0.80, each NG Dice>=0.85, '
    'Good FP<=0.002), NOT the original argmax/three-epoch gate. B: A is false, '
    'but a common fixed sub-0.5 threshold has TP>0 on all three NG images with '
    'Good FP<=0.002, and mean P inside GT exceeds outside on each NG. C: neither '
    'condition holds. D: integrity/software evidence insufficient. No new '
    'production acceptance threshold, confidence-calibration claim or gate change.'
)


def sha_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def safe_path(root, relative):
    root = Path(root).resolve()
    rel = Path(relative)
    if not relative or rel.is_absolute() or rel.drive or '..' in rel.parts:
        raise ValueError('Nonempty scoped relative path required')
    candidate = root / rel
    if not candidate.resolve().is_relative_to(root):
        raise ValueError('Path escapes diagnostic scope')
    for item in (candidate, *candidate.parents):
        if item.exists() and (item.is_symlink() or getattr(item.lstat(), 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError('Links/reparse points refused')
        if item == root:
            break
    return candidate


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_probability(value, valid):
    if (value.dtype != np.float32 or value.shape != (256, 256) or valid.shape != value.shape
            or valid.dtype != np.bool_ or not valid.any() or not np.isfinite(value).all()
            or np.any((value < 0) | (value > 1)) or np.any(value[~valid] != 0)):
        raise ValueError('Finite FP32 256x256 probability [0,1], valid contract and zero padding required')


def load_selected_pixels(mock_root, row):
    """Reproduce approved no-augmentation letterbox; selected identities ONLY."""
    image_path = safe_path(mock_root, row['image_path'])
    if sha_file(image_path) != row['image_sha256']:
        raise ValueError('Selected image SHA256 mismatch')
    with Image.open(image_path) as opened:
        if opened.getexif().get(274, 1) != 1:
            raise ValueError('Pinned four samples require original EXIF orientation 1')
        image = opened.convert('RGB').copy()
    mask = np.zeros((image.height, image.width), dtype=np.uint8)
    if row['is_good'] == 'false':
        mask_path = safe_path(mock_root, row['mask_path'])
        if sha_file(mask_path) != row['mask_sha256']:
            raise ValueError('GT source mask SHA256 mismatch')
        with Image.open(mask_path) as opened:
            if opened.size != image.size or opened.mode not in ('1', 'L', 'P', 'I', 'I;16') or opened.getexif().get(274, 1) != 1:
                raise ValueError('Pinned GT source mask geometry/mode mismatch')
            raw = np.asarray(opened)
            if not set(np.unique(raw)).issubset({0, 255}):
                raise ValueError('Audited binary-255 GT source required')
            mask = (raw > 0).astype(np.uint8)
    elif row['is_good'] != 'true' or row['mask_path'] or row['mask_sha256']:
        raise ValueError('Good source identity must have no mask file')
    scale = 256 / max(image.size)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    left, top = (256 - size[0]) // 2, (256 - size[1]) // 2
    rgb = Image.new('RGB', (256, 256), (128, 128, 128))
    rgb.paste(image.resize(size, Image.Resampling.BILINEAR), (left, top))
    target, valid = np.zeros((256, 256), dtype=bool), np.zeros((256, 256), dtype=bool)
    target[top:top + size[1], left:left + size[0]] = np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST)) > 0
    valid[top:top + size[1], left:left + size[0]] = True
    result = {'sample_id': row['sample_id'], 'source_class_id': int(row['class_id']), 'is_good': row['is_good'] == 'true',
        'image': np.asarray(rgb).copy(), 'target': target, 'valid': valid,
        'geometry': {'resized_wh': list(size), 'padding_ltrb': [left, top, 256 - size[0] - left, 256 - size[1] - top]}}
    for name in ('image', 'target', 'valid'):
        result[name].setflags(write=False)
    return result


def load_phase5c(root, *, expected_report_sha256=REPORT_C_SHA256):
    root = Path(root).resolve()
    report_path = safe_path(root, REPORT_C)
    if sha_file(report_path) != expected_report_sha256:
        raise ValueError('Approved Phase5C report anchor SHA256 mismatch')
    report = read_json(report_path)
    phase_root = safe_path(root, PHASE_C)
    expected, observed = {}, []
    for artifact in report['artifacts']:
        path = safe_path(root, artifact['path'])
        if not path.resolve().is_relative_to(phase_root) or artifact['path'] in expected:
            raise ValueError('Invalid/duplicate Phase5C artifact identity')
        digest = sha_file(path)
        if digest != artifact['sha256'] or path.stat().st_size != artifact['bytes']:
            raise ValueError('Phase5C artifact SHA256/size mismatch: ' + artifact['path'])
        expected[artifact['path']] = artifact
        observed.append(artifact)
    required = [f'{PHASE_C}/result.json', f'{PHASE_C}/run_config.json']
    required += [f'{PHASE_C}/epoch_{epoch:03d}/{sample}/foreground_probability.npy' for epoch in EPOCHS for sample in IDS]
    required += [f'{PHASE_C}/epoch_{epoch:03d}/samples.json' for epoch in EPOCHS]
    if not set(required).issubset(expected):
        raise ValueError('Missing hash-authenticated required artifacts')
    config, result = read_json(phase_root / 'run_config.json'), read_json(phase_root / 'result.json')
    if (config != result['config'] or config != report['configuration'] or result['overfit_succeeded']
            or result['epochs_used'] != 100 or result['optimizer_steps'] != 400
            or report['scientific_overfit_gate'] != 'FAILED' or tuple(result['probability_map_epochs']) != EPOCHS
            or tuple(s['sample_id'] for s in config['selected_samples']) != IDS):
        raise ValueError('Immutable FAILED Phase5C identity/config contract mismatch')
    mock_root = safe_path(root, 'Data/Mock_Data')
    manifest = mock_root / 'metadata/mock_supervised_manifest_v1.csv'
    split_path = mock_root / 'metadata/mock_split_v1.json'
    if sha_file(manifest) != config['manifest_sha256'] or sha_file(split_path) != config['split_sha256']:
        raise ValueError('Immutable canonical manifest/split SHA256 mismatch')
    split = read_json(split_path)
    if split['source_inventory_sha256'] != config['source_inventory_sha256']:
        raise ValueError('Source-inventory metadata provenance mismatch')
    with manifest.open(encoding='utf-8', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['sample_id'] in IDS]
    if len(rows) != 4 or len({r['sample_id'] for r in rows}) != 4:
        raise ValueError('Exactly four canonical selected rows required')
    by_id, inputs, source_hashes = {row['sample_id']: row for row in rows}, [], []
    for selected in config['selected_samples']:
        row = by_id[selected['sample_id']]
        if (split['assignments'][row['sample_id']] != 'train' or selected['partition'] != 'train'
                or row['image_sha256'] != selected['image_sha256'] or (row['mask_sha256'] or None) != selected['mask_sha256']
                or row['fabric_id'] != selected['fabric_id'] or int(row['class_id']) != selected['class_id']
                or row['source_sha256'] != selected['source_sha256']):
            raise ValueError('Selected TRAIN/GT identity mismatch')
        item = load_selected_pixels(mock_root, row)
        inputs.append(item)
        source_hashes.append({k: row[k] for k in ('sample_id', 'image_path', 'image_sha256', 'mask_path', 'mask_sha256')})
    maps = {}
    for epoch in EPOCHS:
        snapshot = read_json(phase_root / f'epoch_{epoch:03d}/samples.json')
        if tuple(s['sample_id'] for s in snapshot) != IDS:
            raise ValueError('Snapshot sample order mismatch')
        values = []
        for item, recorded in zip(inputs, snapshot):
            p = phase_root / f'epoch_{epoch:03d}' / item['sample_id'] / 'foreground_probability.npy'
            value = np.load(p, allow_pickle=False)
            validate_probability(value, item['valid'])
            if int(item['valid'].sum()) != recorded['valid_pixels'] or int(item['target'][item['valid']].sum()) != recorded['gt_foreground_pixels']:
                raise ValueError('Reproduced valid_pixels/GT counts diverge from Phase5C')
            reference = threshold_counts(value, item['target'], item['valid'], 0.50)
            matrix = [[reference['tn'], reference['fp']], [reference['fn'], reference['tp']]]
            if matrix != recorded['confusion_matrix']:
                raise ValueError('Saved probability 0.5 boundary cannot reproduce original argmax confusion')
            value.setflags(write=False)
            values.append(value)
        maps[epoch] = tuple(values)
    integrity = {'report_anchor_sha256': expected_report_sha256, 'phase5c_artifacts_verified': len(observed),
        'raw_fp32_maps_verified': 24, 'selected_source_identities': source_hashes,
        'manifest_sha256': config['manifest_sha256'], 'split_sha256': config['split_sha256'],
        'source_inventory_sha256_retained_not_reaudited': config['source_inventory_sha256'],
        'only_selected_image_mask_pixels_opened': True, 'original_argmax_reproduced_all_snapshots': True,
        'validation_test_real_pixels_used': False, 'source_artifact_sha256': observed}
    return {'inputs': tuple(inputs), 'maps': maps, 'integrity': integrity, 'phase5c_result': result}


def metrics_from_counts(tp, fp, tn, fn):
    return {'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
        'dice': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        'iou': tp / (tp + fp + fn) if tp + fp + fn else None,
        'recall': tp / (tp + fn) if tp + fn else None,
        'precision': tp / (tp + fp) if tp + fp else None,
        'predicted_foreground_pixels': int(tp + fp)}


def threshold_counts(probability, target, valid, threshold):
    if threshold not in THRESHOLDS or target.dtype != np.bool_ or target.shape != valid.shape:
        raise ValueError('Fixed threshold and matching binary GT required')
    validate_probability(probability, valid)
    # Float64 comparison of exact stored FP32 values to nominal fixed thresholds;
    # do not let NumPy silently round the scalar threshold down to FP32.
    prediction, truth = probability[valid].astype(np.float64) > float(threshold), target[valid]
    tp, fp = np.count_nonzero(prediction & truth), np.count_nonzero(prediction & ~truth)
    tn, fn = np.count_nonzero(~prediction & ~truth), np.count_nonzero(~prediction & truth)
    return metrics_from_counts(int(tp), int(fp), int(tn), int(fn))


def sweep(inputs, probabilities):
    if tuple(item['sample_id'] for item in inputs) != IDS or len(probabilities) != 4:
        raise ValueError('Same four pinned samples required')
    rows = []
    for threshold in THRESHOLDS:
        image_rows = []
        for item, value in zip(inputs, probabilities):
            counts = threshold_counts(value, item['target'], item['valid'], threshold)
            image_rows.append({'sample_id': item['sample_id'], 'source_class_id': item['source_class_id'],
                'is_good': item['is_good'], **counts, 'predicted_foreground_fraction': counts['predicted_foreground_pixels'] / int(item['valid'].sum())})
        pooled = metrics_from_counts(*(sum(r[k] for r in image_rows) for k in ('tp', 'fp', 'tn', 'fn')))
        good, ng = next(r for r in image_rows if r['is_good']), [r for r in image_rows if not r['is_good']]
        reference = pooled['dice'] >= 0.90 and pooled['iou'] >= 0.80 and all(r['dice'] >= 0.85 for r in ng) and good['predicted_foreground_fraction'] <= 0.002
        rows.append({'threshold': threshold, 'pooled': pooled, 'per_image': image_rows,
            'good': good, 'minimum_ng_dice': min(r['dice'] for r in ng),
            'reaches_spatial_reference_only_NOT_phase5c_gate': reference})
    return rows


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return None
    if not np.isfinite(values).all():
        raise ValueError('Finite distribution values required')
    return {'count': int(values.size), 'mean': float(values.mean()), 'median': float(np.median(values)),
        'p05': float(np.quantile(values, 0.05)), 'p50': float(np.quantile(values, 0.50)),
        'p95': float(np.quantile(values, 0.95)), 'max': float(values.max())}


def probability_distributions(inputs, probabilities):
    per_image, defects, background, good_values = [], [], [], []
    for item, value in zip(inputs, probabilities):
        truth, valid = item['target'], item['valid']
        fg, bg = value[valid & truth].astype(np.float64), value[valid & ~truth].astype(np.float64)
        defects.append(fg)
        background.append(bg)
        if item['is_good']:
            good_values.append(bg)
        per_image.append({'sample_id': item['sample_id'], 'source_class_id': item['source_class_id'],
            'gt_defect_probability': distribution(fg), 'nondefect_probability': distribution(bg),
            'derived_complement_margin_gt_defect': distribution(2 * fg - 1),
            'derived_complement_margin_nondefect': distribution(2 * bg - 1)})
    grouped = {'gt_defect': np.concatenate(defects), 'nondefect_all_valid': np.concatenate(background), 'good_image': np.concatenate(good_values)}
    return {'per_image': per_image, 'pooled_probability': {k: distribution(v) for k, v in grouped.items()},
        'pooled_derived_complement_margin': {k: distribution(2 * v - 1) for k, v in grouped.items()},
        'margin_definition': '2 * stored P(defect) - 1, float64 analysis of FP32 source values; analytic P(background)=1-P(defect)',
        'exact_original_gpu_background_probability_available': False, 'raw_logit_margin': None,
        'margin_caveat': 'Not a reconstruction of independently rounded original GPU P(background) or original logits; no logits fabricated.'}


def describe(rows, distributions):
    lower = [r for r in rows if r['threshold'] < 0.5 and r['good']['predicted_foreground_fraction'] <= 0.002]
    best = max(lower, key=lambda r: (r['minimum_ng_dice'], r['pooled']['dice'], r['threshold'])) if lower else None
    common = [r for r in lower if all(x['tp'] > 0 for x in r['per_image'] if not x['is_good'])]
    enrichment = all(r['gt_defect_probability']['mean'] > r['nondefect_probability']['mean']
        for r in distributions['per_image'] if r['source_class_id'] != 0)
    strong = [r for r in lower if r['reaches_spatial_reference_only_NOT_phase5c_gate']]
    classification = STRONG if strong else PARTIAL if common and enrichment else WEAK
    fp_onset = {}
    for item in rows[0]['per_image']:
        candidates = [r['threshold'] for r in rows if next(x for x in r['per_image'] if x['sample_id'] == item['sample_id'])['fp'] > 0]
        fp_onset[item['sample_id']] = max(candidates) if candidates else None
    return {'classification': classification, 'classification_rule': CLASSIFICATION_RULE,
        'common_subhalf_spatial_reference_thresholds': [r['threshold'] for r in strong],
        'common_subhalf_nonzero_tp_good_guard_thresholds': [r['threshold'] for r in common],
        'best_descriptive_threshold': best['threshold'] if best else None,
        'ranking_rule': 'Among fixed sub-0.5 thresholds with Good FP<=0.002, maximize minimum NG Dice; ties pooled Dice, then higher threshold. Descriptive only.',
        'fp_first_observed_when_descending_fixed_grid': fp_onset,
        'original_phase5c_gate': 'FAILED — IMMUTABLE; 0.5 argmax unchanged',
        'runtime_threshold_approved': False, 'model_candidate_created': False}

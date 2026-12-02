"""Read-only statistical aggregation of Phase 5A logs; never trains or fixes."""

import argparse
import json
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
DEV_ROOT = ROOT / 'docs/training/development/mock_phase_5a'


def distribution(values):
    if not values:
        return None
    return {'n': len(values), 'mean': statistics.fmean(values), 'median': statistics.median(values),
            'min': min(values), 'max': max(values), 'zero_count': sum(v == 0 for v in values)}


def summarize_steps(rows):
    result = {}
    for c in (0, 1, 2, 3):
        selected = [r for r in rows if r['class_id'] == c]
        if not selected:
            continue
        item = {'steps': len(selected), 'loss': {k: distribution([r['loss'][k] for r in selected])
            for k in ('total', 'cross_entropy', 'foreground_dice_loss')},
            'gradient_groups': {g: distribution([r['gradients'][g]['l2_norm'] for r in selected])
                for g in ('encoder', 'decoder', 'head')},
            'head_channel_l2': {str(channel): distribution([r['gradients']['head_output_channels'][channel]['combined_weight_bias_l2']
                for r in selected]) for channel in range(9)},
            'head_channel_bias_signed': {str(channel): distribution([r['gradients']['head_output_channels'][channel]['bias_gradient_signed']
                for r in selected]) for channel in range(9)}}
        item['own_channel_negative_bias_gradient_fraction'] = sum(r['gradients']['head_output_channels'][c]['bias_gradient_signed'] < 0
            for r in selected) / len(selected)
        result[str(c)] = item
    return result


def analyze(directory):
    with (directory / 'sample_diagnostics.jsonl').open(encoding='utf-8') as stream:
        samples = [json.loads(line) for line in stream]
    with (directory / 'gradient_steps.jsonl').open(encoding='utf-8') as stream:
        gradients = [json.loads(line) for line in stream]
    result = json.loads((directory / 'result.json').read_text(encoding='utf-8'))
    if len(samples) != 404 or len(gradients) != 400:
        raise ValueError('Incomplete sample/gradient coverage')
    sample_keys = {(row['epoch'], row['sample_id']) for row in samples}
    if len(sample_keys) != 404 or {r['epoch'] for r in samples} != set(range(101)):
        raise ValueError('Duplicate/missing per-epoch sample observations')
    if any({r['class_id'] for r in gradients if r['epoch'] == e} != {0, 1, 2, 3} for e in range(1, 101)):
        raise ValueError('Every epoch must have exactly one step per tiny class')
    snapshots = {str(e): [r for r in samples if r['epoch'] == e] for e in (0, 10, 25, 50, 75, 100)}
    windows = {name: summarize_steps([r for r in gradients if low <= r['epoch'] <= high])
               for name, low, high in [('epochs_1_10', 1, 10), ('epochs_11_25', 11, 25),
                   ('epochs_26_50', 26, 50), ('epochs_51_75', 51, 75), ('epochs_76_100', 76, 100), ('all', 1, 100)]}
    final_summaries = []
    for c in (0, 1, 2, 3):
        trajectory = [r for r in samples if r['class_id'] == c]
        first, last = trajectory[0], trajectory[-1]
        soft = str(c) if c else '1'
        final_summaries.append({'class_id': c, 'sample_id': first['sample_id'],
            'gt_pixels': last['gt_foreground_pixels'],
            'initial_correct_probability': first['mean_probability_inside_gt']['correct_class'],
            'final_correct_probability': last['mean_probability_inside_gt']['correct_class'],
            'initial_background_inside': first['mean_probability_inside_gt']['background'],
            'final_background_inside': last['mean_probability_inside_gt']['background'],
            'initial_ce': first['ce_loss'], 'final_ce': last['ce_loss'],
            'initial_dice_loss': first['foreground_dice_loss'], 'final_dice_loss': last['foreground_dice_loss'],
            'initial_own_soft_dice': first['soft_dice_components'][soft] if c else None,
            'final_own_soft_dice': last['soft_dice_components'][soft] if c else None,
            'initial_logits': first['logits_by_class_valid_only'], 'final_logits': last['logits_by_class_valid_only'],
            'final_confusion': last['confusion_matrix'], 'final_hard': last['hard_gt_class'],
            'final_inside_probabilities': last['mean_probability_inside_gt'],
            'final_outside_probabilities': last['mean_probability_outside_gt'],
            'correct_probability_final_minus_epoch75': (last['mean_probability_inside_gt']['correct_class'] -
                next(r for r in trajectory if r['epoch'] == 75)['mean_probability_inside_gt']['correct_class']) if c else None})
    return {'scope': 'OBSERVATIONAL DIAGNOSTICS — NOT CAUSAL PROOF OR PRODUCTION EVIDENCE',
        'coverage': {'sample_rows': len(samples), 'gradient_steps': len(gradients), 'epochs': 100,
            'four_samples_every_epoch': True, 'four_distinct_class_steps_every_epoch': True},
        'replay_exact': result['all_epoch_metrics_exact_match_original'],
        'sample_initial_final': final_summaries, 'snapshot_sample_diagnostics': snapshots,
        'gradient_windows': windows,
        'caveats': ['Gradient group dimensions differ; use RMS or same-group comparisons, not raw encoder-vs-head norm ranking.',
            'Raw gradient norms and signed bias gradients are not AdamW parameter updates; moments and weight decay matter.',
            'Scalar CE/Dice contributions are not CE/Dice gradient decomposition.',
            'Pixel counts and observational associations do not establish a unique causal root cause.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', args.version):
        raise ValueError('Safe diagnostic version required')
    directory = DEV_ROOT / args.version
    analysis = analyze(directory)
    with (directory / 'analysis.json').open('x', encoding='utf-8') as stream:
        json.dump(analysis, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'analysis_path': str(directory / 'analysis.json'), 'coverage': analysis['coverage'],
                      'replay_exact': analysis['replay_exact']}))

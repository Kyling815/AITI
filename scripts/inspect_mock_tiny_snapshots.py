"""Retrospective CPU snapshot inspection; NO optimizer and NO weight updates.

Decompose ORIGINAL weighted CE/Dice head gradients at epoch100, without
modifying .grad or the recorded GPU replay. No counterfactual loss weights.
"""

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from backend.app.ai.mock_model_baseline import build_mock_baseline, tensor_sha256
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from backend.app.ai.mock_training_loop import MockMaskedLoss, _forward
from scripts.run_mock_tiny_diagnostics import ORIGINAL, DEV_ROOT, verify_reference
from torch.utils.data import DataLoader


def head_loss_decomposition(model, logits, target, valid):
    parts = MockMaskedLoss().components(logits, target, valid)
    parameters = (model.head.weight, model.head.bias)
    total = torch.autograd.grad(parts['total'], parameters, retain_graph=True)
    ce = torch.autograd.grad(0.5 * parts['cross_entropy'], parameters, retain_graph=True)
    dice = torch.autograd.grad(0.5 * parts['foreground_dice_loss'], parameters)
    error = max(float((t - a - b).abs().max()) for t, a, b in zip(total, ce, dice))
    result = []
    for c in range(9):
        a = torch.cat([ce[0][c].flatten(), ce[1][c:c+1]]).double()
        b = torch.cat([dice[0][c].flatten(), dice[1][c:c+1]]).double()
        an, bn = float(a.norm()), float(b.norm())
        result.append({'class_id': c, 'weighted_ce_l2': an, 'weighted_dice_l2': bn,
            'combined_l2': float((a + b).norm()), 'ce_to_dice_norm_ratio': an / bn if bn else None,
            'cosine_ce_dice': float(torch.dot(a, b)) / (an * bn) if an and bn else None,
            'weighted_ce_bias_gradient': float(ce[1][c]), 'weighted_dice_bias_gradient': float(dice[1][c]),
            'combined_bias_gradient': float(total[1][c])})
    return {'loss': {k: float(parts[k].detach()) for k in ('total', 'cross_entropy', 'foreground_dice_loss')},
        'head_channels': result, 'linear_decomposition_max_abs_error': error,
        'parameter_grad_fields_untouched': all(p.grad is None for p in model.parameters())}


def inspect(directory):
    torch.set_num_threads(2)
    snapshot_rows = []
    for epoch in (0, 10, 25, 50, 75, 100):
        path = directory / f'epoch_{epoch:03d}/diagnostic_state.pt'
        payload = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        if (payload['epoch'] != epoch or payload['model_candidate'] or payload['release_eligible']
                or payload['production_approved'] or payload['schema'] != 'MOCK_PHASE_5A_DIAGNOSTIC_ONLY_V1'):
            raise ValueError('Invalid diagnostic-only snapshot')
        if [g['lr'] for g in payload['optimizer_state']['param_groups']] != [3e-5, 3e-4]:
            raise ValueError('Snapshot optimizer LR mismatch')
        snapshot_rows.append({'epoch': epoch, 'file_bytes': path.stat().st_size,
            'head_bias': payload['model_state']['head.bias'].tolist(),
            'head_weight_channel_l2': payload['model_state']['head.weight'].double().flatten(1).norm(dim=1).tolist(),
            'optimizer_parameter_states': len(payload['optimizer_state']['state']),
            'model_candidate': False, 'release_eligible': False})
        del payload
    # Only the four original TRAIN records; no validation/test model evaluation.
    source = MockDatasetSource(ROOT / 'Data/Mock_Data')
    reference = json.loads(ORIGINAL.read_text(encoding='utf-8'))
    dataset = verify_reference(reference, source)
    payload = torch.load(directory / 'epoch_100/diagnostic_state.pt', map_location='cpu', weights_only=True, mmap=True)
    model = build_mock_baseline()
    model.load_state_dict(payload['model_state'], strict=True)
    del payload
    model.eval()
    before = {k: tensor_sha256(v) for k, v in model.state_dict().items()}
    decompositions = []
    for raw in DataLoader(dataset, batch_size=1, shuffle=False):
        if bool(raw['is_good'][0]):
            continue
        logits, batch = _forward(model, raw, dataset.source.split_sha256, torch.device('cpu'))
        row = head_loss_decomposition(model, logits, batch.mask, batch.valid_pixels)
        row.update(sample_id=batch.sample_ids[0], gt_class_id=int(raw['class_id'][0]))
        decompositions.append(row)
    unchanged = before == {k: tensor_sha256(v) for k, v in model.state_dict().items()}
    if not unchanged or not all(row['parameter_grad_fields_untouched'] for row in decompositions):
        raise ValueError('Retrospective inspection changed weights/grad fields')
    return {'scope': 'CPU INSPECTION OF EPOCH100 SNAPSHOT — NO OPTIMIZER, NO TRAINING, ORIGINAL 0.5/0.5 LOSS',
        'snapshots': snapshot_rows, 'weighted_head_gradient_decompositions': decompositions,
        'model_state_unchanged': unchanged, 'optimizer_steps': 0,
        'caveat': 'Local gradients at post-epoch100 CPU snapshot, not the raw GPU pre-step gradient trajectory; not a causal intervention.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', args.version):
        raise ValueError('Safe diagnostic version required')
    directory = DEV_ROOT / args.version
    result = inspect(directory)
    with (directory / 'checkpoint_inspection.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'path': str(directory / 'checkpoint_inspection.json'), 'snapshots': 6,
        'optimizer_steps': 0, 'model_state_unchanged': result['model_state_unchanged']}))

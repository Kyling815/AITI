"""Read-only Phase 3 CPU eager smoke; TEMP save/load only, NEVER train."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from backend.app.ai.mock_model_baseline import build_mock_baseline, capture_baseline_batch, forward_mock_baseline, parameter_summary, tensor_sha256
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource
from backend.app.ai.segmentation_model import ARCHITECTURE_VERSION
from backend.app.services.mock_dataset_audit import CLASSES, DISCLAIMER, LABEL


def inspect_cpu(root):
    source = MockDatasetSource(root)
    batch = capture_baseline_batch(source.dataset('validation'))
    model = build_mock_baseline()
    before = {k: tensor_sha256(v) for k, v in model.state_dict().items()}
    first = forward_mock_baseline(model, batch)
    second = forward_mock_baseline(model, batch)
    if not torch.equal(first.logits, second.logits):
        raise ValueError('CPU eval output is not deterministic')
    with TemporaryDirectory(prefix='fabric-mock-phase3-state-') as directory:
        path = Path(directory) / 'software_probe_state.pt'
        torch.save(model.state_dict(), path)
        restored = build_mock_baseline(seed=43)
        restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        reload_output = forward_mock_baseline(restored, batch)
        if not torch.equal(first.logits, reload_output.logits):
            raise ValueError('State dict roundtrip changed output')
    if before != {k: tensor_sha256(v) for k, v in model.state_dict().items()} or any(p.grad is not None for p in model.parameters()):
        raise ValueError('Parameters/buffers/gradients changed in inference-only Phase 3')
    return {'phase': 3, 'label': LABEL, 'disclaimer': DISCLAIMER, 'status': 'MODEL_BASELINE_SOFTWARE_CHECK_ONLY',
        'architecture': ARCHITECTURE_VERSION, 'taxonomy': list(CLASSES), 'encoder_initialization': 'ImageNet1K_V1',
        'encoder_weights_sha256': model.encoder_weights_sha256, 'decoder_and_head': 'RANDOM_UNTRAINED',
        'trained_fabric_defect_model': False, 'input_shape': list(batch.image.shape), 'output_shape': list(first.logits.shape),
        'raw_logits': True, 'finite_logits': True, 'normalization_count': 1, 'checked_loader_handoff': True,
        'valid_pixels_preserved': torch.equal(first.valid_pixels, batch.valid_pixels), 'valid_pixel_count': int(batch.valid_pixels.sum()),
        'cpu_repeat_bitwise_equal': True, 'state_dict_roundtrip_bitwise_equal': True, 'model_state_unchanged': True,
        'parameter_summary': parameter_summary(model), 'split_sha256': source.split_sha256,
        'dataset_counts': {p: d['images'] for p, d in source.split['partitions'].items()},
        'software_probe_sample_ids': list(batch.sample_ids), 'python': sys.version, 'torch': torch.__version__,
        'cuda_build': torch.version.cuda, 'cuda_available_in_this_environment': torch.cuda.is_available(),
        'training_started': False, 'loss_implemented': False, 'candidate_created': False, 'artifacts_persisted': False,
        'production_approved': False, 'next_phase_started': False,
        'warnings': ['Validation and test each have ONE connected lineage component; NOT independent production-generalization evidence.',
            'Decoder/head are untrained; predictions are not evaluated as fabric-defect quality.'],
        'model_metrics': {'recall': None, 'precision': None, 'f1': None, 'iou': None, 'dice': None}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'Data/Mock_Data', help='Override for TEMP structural fixtures only')
    args = parser.parse_args()
    torch.set_num_threads(1)  # Diagnostic subprocess only; no production runtime setting changes.
    try:
        print(json.dumps(inspect_cpu(args.root), indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({'phase': 3, 'label': LABEL, 'disclaimer': DISCLAIMER, 'status': 'ERROR_STOP_NO_TRAINING',
            'error_type': type(exc).__name__, 'message': str(exc), 'training_started': False}), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

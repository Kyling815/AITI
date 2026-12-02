"""Mock Training Phase 1 only: propose/publish/verify split, never train."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.services.mock_dataset_split import prepare_split, publish_split, verify_existing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'Data/Mock_Data', help='Override for TEMP fixtures only')
    parser.add_argument('--seed', type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--write-split', action='store_true')
    mode.add_argument('--verify-existing', action='store_true')
    parser.add_argument('--summary', action='store_true')
    args = parser.parse_args()
    try:
        result = verify_existing(args.root, seed=args.seed) if args.verify_existing else prepare_split(args.root, seed=args.seed)
        if args.write_split:
            result['publication'] = publish_split(args.root, result)
        if args.summary:
            result.pop('assignments')
            result.pop('groups')
            for part in result['partitions'].values():
                part.pop('sample_ids')
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as exc:
        print(json.dumps({'phase': 1, 'label': 'MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT',
            'disclaimer': 'NOT PRODUCTION EVIDENCE', 'status': 'ERROR_STOP_NO_TRAINING',
            'error_type': type(exc).__name__, 'message': str(exc), 'training_started': False,
            'next_phase_started': False}), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

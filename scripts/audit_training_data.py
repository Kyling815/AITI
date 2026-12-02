"""Training Phase0 READ-ONLY inventory. Prints JSON; never trains/writes datasets."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.services.training_data_audit import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--summary", action="store_true", help="Omit per-file details; retain counts, errors and leakage findings")
    args = parser.parse_args()
    try:
        result = audit(args.root)
    except Exception as exc:
        print(json.dumps({"training_phase": 0, "status": "AUDIT_FAILED_STOP", "error_type": type(exc).__name__,
                          "message": str(exc), "training_performed": False}), file=sys.stderr)
        return 1
    if args.summary:
        for key in ("raster_metadata", "canonical_rows", "duplicate_hash_groups"):
            result.pop(key)
        result["masks"].pop("pair_details")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0  # Successful audit is NOT permission to train; inspect BLOCKED status.


if __name__ == "__main__":
    raise SystemExit(main())

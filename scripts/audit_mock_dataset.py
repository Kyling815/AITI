"""Mock Training Phase 0 only. Never train, split, tune or activate."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.services.mock_dataset_audit import audit_mock, write_canonical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "Data/Mock_Data", help="Bounded mock root; override for TEMP test fixtures only")
    parser.add_argument("--write-canonical", action="store_true", help="Create only metadata/mock_supervised_manifest_v1.csv after a valid audit; refuse overwrite")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    try:
        report = audit_mock(args.root)
        if args.write_canonical:
            publication = write_canonical(args.root, report)
            report = audit_mock(args.root)
            report["canonical_manifest_publication"] = publication
        if args.summary:
            for name in ("inventory", "canonical_rows", "duplicate_raster_sha256", "source_reuse", "legacy_rows_excluded",
                         "legacy_subset_source_overlap", "duplicate_canonical_images", "shared_derivation_templates"):
                report.pop(name)
            report["mask_pairs"].pop("details")
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if not report["errors"] else 2
    except Exception as exc:
        print(json.dumps({"label": "MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT", "disclaimer": "NOT PRODUCTION EVIDENCE",
            "phase": 0, "status": "ERROR_STOP", "error_type": type(exc).__name__, "message": str(exc),
            "training_started": False, "next_phase_started": False}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

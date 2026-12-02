"""Phase 1 MOCK-only split. No augmentation, loader, training or activation.

Exact bounded metadata-only search: source lineage and ALL file content hashes
(including repeated binary masks) are inseparable. Legacy lot-like role names
are diagnostics, never fabricated capture provenance. No model metrics used.
"""

from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path, PurePosixPath
import random
import re

from backend.app.services.mock_dataset_audit import (
    CLASSES, DISCLAIMER, FABRICS, LABEL, OUTPUT as CANONICAL, audit_mock, csv_bytes, is_link, scoped_path, sha_file,
)


OUTPUT = "metadata/mock_split_v1.json"
PARTITIONS = ("train", "validation", "test")
RATIOS = (0.7, 0.15, 0.15)
MAX_COMPONENTS = 10  # v1 is an exact solver for the current small mock corpus.
HASH = re.compile(r"^[0-9a-f]{64}$")


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _relative(value):
    return isinstance(value, str) and bool(value) and not (
        value.startswith("/") or "\\" in value or ":" in value or ".." in PurePosixPath(value).parts)


def validate_rows(rows):
    if not rows:
        raise ValueError("No canonical samples")
    seen, image_labels = set(), {}
    for row in rows:
        sid = row["sample_id"]
        if not isinstance(sid, str) or not sid or sid != sid.strip() or sid in seen:
            raise ValueError("Invalid/duplicate sample_id")
        seen.add(sid)
        index = row["class_id"]
        if type(index) is not int or not 0 <= index < len(CLASSES) or row["class_name"] != CLASSES[index]:
            raise ValueError("Requested nine-class taxonomy/order mismatch")
        good = index == 0
        if type(row["is_good"]) is not bool or row["is_good"] != good:
            raise ValueError("Good/class declaration mismatch")
        if row["fabric_id"] not in FABRICS or row["mock_data"] is not True or row["production_approved"] is not False:
            raise ValueError("Only approved-scope mock declarations are supported")
        if row["origin"] != ("derived_good" if good else "synthetic_defect"):
            raise ValueError("Unexpected origin declaration")
        for key in ("image_sha256", "source_sha256"):
            if not HASH.fullmatch(row[key]):
                raise ValueError("Missing/invalid image or original-source hash")
        if row["source_group"] != "source_sha256:" + row["source_sha256"]:
            raise ValueError("Source group must bind the original copy hash")
        for key in ("image_path", "source_image_path"):
            if not _relative(row[key]):
                raise ValueError("Path outside mock-relative scope")
        if not row["image_path"].startswith("fabrics/"):
            raise ValueError("Only canonical fabrics/ samples may be split")
        if good:
            if row["mask_path"] or row["mask_sha256"]:
                raise ValueError("Phase 1 must not create or accept Good masks")
        elif (not _relative(row["mask_path"]) or not HASH.fullmatch(row["mask_sha256"])
              or PurePosixPath(row["mask_path"]).stem != PurePosixPath(row["image_path"]).stem + "_mask"):
            raise ValueError("Invalid defect mask/hash/pairing declaration")
        digest = row["image_sha256"]
        if digest in image_labels and image_labels[digest] != index:
            raise ValueError("Identical image bytes with conflicting class labels")
        image_labels[digest] = index
    if {r["class_id"] for r in rows} != set(range(len(CLASSES))):
        raise ValueError("Canonical corpus does not support all requested classes")


def connected_groups(rows):
    """Transitive union, independent of input ordering and RNG seed."""
    rows = sorted(rows, key=lambda r: r["sample_id"])
    validate_rows(rows)
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    tokens = {}
    for i, row in enumerate(rows):
        keys = [("source", row["source_group"])]
        # A hash joins across roles too: source bytes may equal another input.
        keys += [("content", row[key]) for key in ("source_sha256", "image_sha256", "mask_sha256") if row[key]]
        for key in keys:
            if key in tokens:
                a, b = find(i), find(tokens[key])
                parent[max(a, b)] = min(a, b)
            else:
                tokens[key] = i
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    result = []
    for members in groups.values():
        ids = sorted(r["sample_id"] for r in members)
        gid = "component_" + hashlib.sha256("\n".join(ids).encode()).hexdigest()[:24]
        result.append({"group_id": gid, "rows": members, "sample_ids": ids,
            "classes": Counter(r["class_id"] for r in members),
            "fabric_classes": Counter((r["fabric_id"], r["class_id"]) for r in members)})
    result.sort(key=lambda g: g["group_id"])
    if len({g["group_id"] for g in result}) != len(result):
        raise ValueError("Component id collision")
    return result


def _candidate_score(groups, choices, totals, fabric_classes, tie_values):
    counts, classes, pairs = [0] * 3, [Counter() for _ in PARTITIONS], [Counter() for _ in PARTITIONS]
    for i, (group, split) in enumerate(zip(groups, choices)):
        counts[split] += len(group["rows"])
        classes[split].update(group["classes"])
        pairs[split].update(group["fabric_classes"])
    if 0 in counts or set(classes[0]) != set(range(len(CLASSES))):
        return None
    missing_pairs = sum(not pairs[s][key] for s in range(3) for key in fabric_classes)
    missing_eval_classes = sum(not classes[s][i] for s in (1, 2) for i in range(len(CLASSES)))
    total = sum(counts)
    size_error = sum(((counts[s] - RATIOS[s] * total) / total) ** 2 for s in range(3))
    class_error = sum(((classes[s][i] - RATIOS[s] * n) / n) ** 2 for s in range(3) for i, n in totals.items())
    tie = sum(tie_values[i][s] for i, s in enumerate(choices))
    return (missing_pairs, missing_eval_classes, round(size_error, 14), round(class_error, 14), tie)


def check_assignments(rows, assignments):
    validate_rows(rows)
    if set(assignments) != {r["sample_id"] for r in rows} or any(s not in PARTITIONS for s in assignments.values()):
        raise ValueError("Assignments must cover exactly every canonical sample once")
    groups = connected_groups(rows)
    if any(len({assignments[r["sample_id"]] for r in g["rows"]}) != 1 for g in groups):
        raise ValueError("Source/content/mask connected component leaks across partitions")
    parts = {p: [r for r in rows if assignments[r["sample_id"]] == p] for p in PARTITIONS}
    if any(not values for values in parts.values()) or {r["class_id"] for r in parts["train"]} != set(range(9)):
        raise ValueError("Nonempty partitions and full training class coverage required")
    overlap = {}
    for field in ("source_group", "image_sha256", "mask_sha256", "source_sha256"):
        sets = {p: {r[field] for r in values if r[field]} for p, values in parts.items()}
        overlaps = {f"{a}/{b}": sorted(sets[a] & sets[b]) for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))}
        if any(overlaps.values()):
            raise ValueError("Cross-split hash/source overlap")
        overlap[field] = overlaps
    return {"all_samples_assigned_exactly_once": True, "connected_components_disjoint": True,
            "cross_split_overlaps": overlap, "train_all_nine_classes": True}


def _statistics(rows):
    by_class = Counter(r["class_id"] for r in rows)
    by_fabric = {f: Counter(r["class_id"] for r in rows if r["fabric_id"] == f) for f in FABRICS}
    return {"images": len(rows), "good": by_class[0], "defect": len(rows) - by_class[0],
        "source_groups": len({r["source_group"] for r in rows}),
        "class_counts": {name: by_class[i] for i, name in enumerate(CLASSES)},
        "missing_classes": [name for i, name in enumerate(CLASSES) if not by_class[i]],
        "per_fabric": {f: {"images": sum(counts.values()), "class_counts": {name: counts[i] for i, name in enumerate(CLASSES)},
            "missing_classes": [name for i, name in enumerate(CLASSES) if not counts[i]]} for f, counts in by_fabric.items()}}


def propose_split(rows, *, manifest_sha256, source_inventory_sha256, seed=42):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer in [0, 2**32)")
    if not HASH.fullmatch(manifest_sha256) or not HASH.fullmatch(source_inventory_sha256):
        raise ValueError("Canonical manifest and source inventory SHA-256 required")
    rows = sorted(rows, key=lambda r: r["sample_id"])
    groups = connected_groups(rows)
    if len(groups) < 3:
        raise ValueError("Not enough independent source/content/mask components for three nonempty partitions")
    if len(groups) > MAX_COMPONENTS:
        raise ValueError("Exact v1 solver supports at most 10 components; review a new algorithm/version, not random fallback")
    totals = Counter(r["class_id"] for r in rows)
    pairs = [(f, i) for f in FABRICS for i in range(len(CLASSES))]
    rng = random.Random(seed)
    tie_values = [[rng.random() for _ in PARTITIONS] for _ in groups]
    best, best_choices, feasible = None, None, 0
    for choices in product(range(3), repeat=len(groups)):
        score = _candidate_score(groups, choices, totals, pairs, tie_values)
        if score is not None:
            feasible += 1
            if best is None or score < best:
                best, best_choices = score, choices
    if best_choices is None:
        raise ValueError("No disjoint nonempty split supports all training classes; acquire more independent mock groups")
    assignments = {r["sample_id"]: PARTITIONS[choice] for group, choice in zip(groups, best_choices) for r in group["rows"]}
    checks = check_assignments(rows, assignments)
    partitions = {}
    for p in PARTITIONS:
        selected = [r for r in rows if assignments[r["sample_id"]] == p]
        partitions[p] = {**_statistics(selected), "ratio": len(selected) / len(rows),
            "sample_ids": sorted(r["sample_id"] for r in selected),
            "component_ids": sorted(g["group_id"] for g, s in zip(groups, best_choices) if PARTITIONS[s] == p)}
    lot_roles = {p: {r["lot_group"] for r in rows if assignments[r["sample_id"]] == p and r.get("lot_group")} for p in PARTITIONS}
    warnings = [
        "MOCK held-out development test only; NOT fresh production locked-test evidence.",
        "Legacy lot_group values are role-like folder names, not verified acquisition lots; no roll/lot/camera independence claimed.",
        "Ratios are approximate because entire source/content/mask components are indivisible.",
        "Identical binary mask templates are grouped, but near-duplicate morphology/generator-family reuse is not ruled out.",
        "Test labels/counts were used only for split coverage, never checkpoint/threshold selection or model quality scoring.",
        "Full class coverage does not imply enough independent samples for reliable statistical quality estimates."]
    if best[0] or best[1]:
        warnings.append("Coverage gaps remain: inspect missing classes/per-fabric coverage before further phase approval.")
    return {"schema_version": 1, "phase": 1, "algorithm_version": "mock_grouped_split_v1", "label": LABEL, "disclaimer": DISCLAIMER,
        "status": "SPLIT_READY_WITH_COVERAGE_WARNINGS" if best[0] or best[1] else "SPLIT_READY_FOR_REVIEW_NOT_TRAINING_APPROVAL",
        "scope": "Data/Mock_Data ONLY", "path_base": "Data/Mock_Data", "mock_data": True,
        "manifest": {"path": CANONICAL, "sha256": manifest_sha256, "samples": len(rows)},
        "source_inventory_sha256": source_inventory_sha256, "taxonomy": dict(enumerate(CLASSES)), "seed": seed,
        "requested_ratios": dict(zip(PARTITIONS, RATIOS)),
        "grouping_policy": {"hard": ["source_group", "source_sha256", "image_sha256", "mask_sha256", "transitive_content_overlap_across_roles"],
            "lot_group": "DIAGNOSTIC_ONLY_LEGACY_ROLE_NAMES_NOT_ACQUISITION_IDS", "real_capture_provenance_verified": False},
        "optimization": {"method": "bounded_exhaustive_metadata_only", "max_components": MAX_COMPONENTS,
            "examined": 3 ** len(groups), "feasible": feasible,
            "objective_order": ["missing_fabric_class_pairs_all_partitions", "missing_validation_test_classes", "sample_ratio_squared_error", "class_ratio_squared_error", "seeded_tie_break"],
            "selected_objective_without_seed_tie": list(best[:4]), "uses_model_metrics": False},
        "source_groups": len({r["source_group"] for r in rows}), "connected_components": len(groups),
        "groups": [{"component_id": g["group_id"], "partition": PARTITIONS[s], "sample_ids": g["sample_ids"],
            "source_groups": sorted({r["source_group"] for r in g["rows"]}), "statistics": _statistics(g["rows"])} for g, s in zip(groups, best_choices)],
        "assignments": dict(sorted(assignments.items())), "partitions": partitions, "checks": checks,
        "legacy_lot_role_overlap": {f"{a}/{b}": sorted(lot_roles[a] & lot_roles[b]) for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))},
        "warnings": warnings, "augmentation_applied": False, "masks_written": False, "training_started": False,
        "thresholds_tuned": False, "production_approved": False, "fresh_locked_test": False, "next_phase_started": False,
        "model_metrics": {"recall": None, "precision": None, "f1": None, "iou": None, "dice": None}}


def prepare_split(mock_root, *, seed=42):
    supplied = Path(mock_root).absolute()
    if not supplied.is_dir() or is_link(supplied):
        raise ValueError("A physical Mock_Data directory is required")
    root = supplied.resolve()
    report = audit_mock(root)
    manifest = scoped_path(root, root, CANONICAL)
    if report["errors"] or not report["canonical_candidate_valid"] or not manifest.is_file():
        raise ValueError("Valid existing Phase 0 canonical manifest and scoped audit required")
    if manifest.read_bytes() != csv_bytes(report["canonical_rows"]):
        raise ValueError("Canonical manifest changed; no split allowed")
    result = propose_split(report["canonical_rows"], manifest_sha256=sha_file(manifest),
                           source_inventory_sha256=report["source_inventory_sha256"], seed=seed)
    result["input_audit"] = {"source_files": report["source_files"], "canonical_images": report["canonical_sample_count"],
        "canonical_defect_pairs": report["mask_pairs"]["canonical"], "all_mock_valid_binary_pairs": report["mask_pairs"]["valid_binary_geometry"],
        "mask_pairing_geometry_checks": "PASS_SCOPED_PHASE0_REAUDIT", "good_masks_generated": False}
    return result


def publish_split(mock_root, split):
    fresh = prepare_split(mock_root, seed=split["seed"])
    content = json_bytes(split)
    if content != json_bytes(fresh):
        raise ValueError("Stale/tampered split or changed source data; publication refused")
    root = Path(mock_root).resolve()
    target = scoped_path(root, root, OUTPUT)
    if target.exists():
        if target.read_bytes() != content:
            raise FileExistsError("Immutable mock_split_v1.json differs; review a new version, never overwrite")
        action = "EXISTING_IDENTICAL_UNCHANGED"
    else:
        target.parent.mkdir(exist_ok=True)
        with target.open("xb") as stream:
            stream.write(content)
        action = "CREATED_EXCLUSIVE"
    return {"path": OUTPUT, "sha256": sha_file(target), "action": action}


def verify_existing(mock_root, *, seed=42):
    expected = prepare_split(mock_root, seed=seed)
    root = Path(mock_root).resolve()
    path = scoped_path(root, root, OUTPUT)
    if not path.is_file() or path.read_bytes() != json_bytes(expected):
        raise ValueError("Missing/stale/tampered immutable split; no automatic rewrite")
    return expected

"""MOCK ONLY Phase 0: bounded audit and canonical CSV, no split/loader/trainer.

No production registries or datasets outside the supplied mock root are read.
All original pixels/labels stay unchanged. CSV class_id is a future semantic
mapping for binary foreground, NOT a claim that source masks store ids 1..8.
"""

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import stat

from backend.app.services.training_data_audit import IMAGE_EXTENSIONS, csv_rows, image_info, mask_pair_info, sha_file


LABEL = "MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT"
DISCLAIMER = "NOT PRODUCTION EVIDENCE"
CLASSES = ("background", "broken_or_loose_yarn", "crease_or_pressure_line", "foreign_fiber",
           "hole_or_cut", "missing_structure_or_loop", "scratch_or_abrasion", "stain_or_oil", "texture_distortion")
FABRICS = {"fabric_001": "fabric_A_warp_knit_mesh", "fabric_002": "fabric_B_brushed_pile_velour_like"}
OUTPUT = "metadata/mock_supervised_manifest_v1.csv"
FIELDS = ("sample_id", "image_path", "mask_path", "fabric_id", "class_name", "class_id", "is_good",
          "source_group", "lot_group", "origin", "image_sha256", "mask_sha256", "source_image_path",
          "source_sha256", "source_manifest", "source_manifest_line", "declared_subset", "crop_box_xywh",
          "mask_encoding", "lot_group_verified_capture", "mock_data", "production_approved")


def is_link(path):
    return path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def scoped_path(root, base, value):
    """Fail closed before opening any absolute/escaping/symlinked path."""
    if not value or Path(value).is_absolute():
        raise ValueError("Expected a nonempty relative mock path")
    candidate = base / value
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("Path escapes Mock_Data")
    # Resolve alone is insufficient: a link back inside scope is also refused.
    cursor = candidate.absolute()
    while cursor != root:
        if cursor.exists() and is_link(cursor):
            raise ValueError("Links/reparse points are not permitted in Mock_Data")
        if cursor.parent == cursor:
            raise ValueError("Unbounded path")
        cursor = cursor.parent
    return resolved


def scoped_files(root):
    for path in sorted(root.iterdir()):
        if is_link(path):
            raise ValueError("Links/reparse points are not permitted in Mock_Data: " + path.name)
        if path.is_dir():
            yield from scoped_files(path)
        elif path.is_file():
            yield path


def role(path):
    parts = path.parts
    if parts[0] == "metadata":
        return "generated_metadata"
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        return "source_metadata"
    if parts[0] == "fabric_synthetic_testset":
        if len(parts) == 2 and path.stem.endswith("_contact"):
            return "contact_sheet"
        if len(parts) > 2:
            return {"original": "original_copy", "synthetic_good": "synthetic_good",
                    "synthetic_defect": "legacy_synthetic_defect", "defect_masks": "legacy_synthetic_mask"}.get(parts[2], "unclassified")
    if parts[0] == "fabrics" and len(parts) > 3:
        if parts[2] == "masks":
            return "canonical_synthetic_mask"
        if parts[2:4] == ("images", "good"):
            return "derived_good"
        if parts[2:4] == ("images", "defect"):
            return "canonical_synthetic_defect"
    return "unclassified"


def csv_bytes(records):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, FIELDS, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    for record in sorted(records, key=lambda r: (r["fabric_id"], r["image_path"])):
        writer.writerow({key: str(value).lower() if type(value) is bool else value for key, value in record.items() if key in FIELDS})
    return stream.getvalue().encode("utf-8")


def audit_mock(mock_root):
    supplied = Path(mock_root).absolute()
    if not supplied.is_dir() or is_link(supplied):
        raise ValueError("A physical Mock_Data directory is required")
    root = supplied.resolve()
    files = list(scoped_files(root))
    inventory, errors, records, pairs, legacy_rows = {}, [], [], [], []
    def error(code, path, detail=""):
        errors.append({"code": code, "path": str(path.relative_to(root)) if path.is_relative_to(root) else "REFUSED_OUTSIDE_SCOPE", "detail": detail})
    for path in files:
        rel = path.relative_to(root).as_posix()
        item = {"path": rel, "role": role(Path(rel)), "bytes": path.stat().st_size}
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            item.update(image_info(path))
            item["path"] = rel
            if not item["readable"]:
                error("UNREADABLE_IMAGE", path)
        else:
            item["sha256"] = sha_file(path)
            if path.suffix.lower() == ".json":
                try:
                    json.loads(path.read_text(encoding="utf-8-sig"))
                except (ValueError, OSError) as exc:
                    error("INVALID_JSON", path, type(exc).__name__)
            elif path.suffix.lower() == ".csv":
                try:
                    csv_rows(path)
                except (ValueError, OSError, csv.Error) as exc:
                    error("INVALID_CSV", path, type(exc).__name__)
        if item["role"] == "unclassified":
            error("UNCLASSIFIED_RASTER", path)
        inventory[rel] = item

    def info(path):
        return inventory.get(path.relative_to(root).as_posix(), {})
    def original(fabric, name):
        if not name or Path(name).name != name or "\\" in name:
            raise ValueError("Source must be a basename declared in original/")
        path = scoped_path(root, root, f"fabric_synthetic_testset/{FABRICS[fabric]}/original/{name}")
        if not info(path).get("readable"):
            raise ValueError("Missing/unreadable original copy INSIDE Mock_Data")
        return path
    def check_pair(image, mask, family):
        result = mask_pair_info(image, mask)
        result.update(image=image.relative_to(root).as_posix(), mask=mask.relative_to(root).as_posix(), family=family)
        pairs.append(result)
        if not result["valid_binary_geometry"]:
            error("INVALID_MASK_PAIR", mask)
        return result

    for fabric in FABRICS:
        base = root / "fabrics" / fabric
        manifest = base / "manifest.csv"
        if not manifest.is_file():
            error("MISSING_CANONICAL_MANIFEST", manifest)
            continue
        for line, row in enumerate(csv_rows(manifest), 2):
            try:
                image = scoped_path(root, base, row["file_path"])
                if not info(image).get("readable"):
                    raise ValueError("Missing/unreadable canonical image")
                good = row["quality"] == "good"
                if row["quality"] not in {"good", "defect"}:
                    raise ValueError("Unknown quality declaration")
                name = "background" if good else row["defect_category"]
                if name not in CLASSES or (not good and name == "background"):
                    raise ValueError("Class not in requested nine-class taxonomy")
                parts = image.relative_to(base).parts
                if parts[:2] != ("images", "good" if good else "defect") or (not good and image.parent.name != name):
                    raise ValueError("Image folder disagrees with manifest label/class")
                mask = scoped_path(root, base, row["mask_path"]) if row.get("mask_path") else None
                if good and (mask is not None or row.get("defect_category")):
                    raise ValueError("Good declares defect class/mask")
                if not good and mask is None:
                    raise ValueError("Defect requires explicit mask")
                notes = row.get("notes", "").casefold()
                if (good and "real-good crop" not in notes) or (not good and "synthetic" not in notes):
                    raise ValueError("Origin declaration is missing/ambiguous")
                if mask:
                    if mask.relative_to(base).parts[:2] != ("masks", "defect") or mask.parent.name != name or mask.stem != image.stem + "_mask":
                        raise ValueError("Mask class/stem is not a 1:1 image pairing")
                    check_pair(image, mask, "canonical")
                source = original(fabric, row["source_image"])
                source_hash = info(source)["sha256"]
                rel = image.relative_to(root).as_posix()
                records.append({"sample_id": fabric + "_" + hashlib.sha256(rel.encode()).hexdigest()[:20],
                    "image_path": rel, "mask_path": mask.relative_to(root).as_posix() if mask else "",
                    "fabric_id": fabric, "class_name": name, "class_id": CLASSES.index(name), "is_good": good,
                    "source_group": "source_sha256:" + source_hash, "lot_group": row.get("lot", ""),
                    "origin": "derived_good" if good else "synthetic_defect", "image_sha256": info(image)["sha256"],
                    "mask_sha256": info(mask).get("sha256", "") if mask else "", "source_image_path": source.relative_to(root).as_posix(),
                    "source_sha256": source_hash, "source_manifest": manifest.relative_to(root).as_posix(), "source_manifest_line": line,
                    "declared_subset": row.get("subset", ""), "crop_box_xywh": row.get("crop_box_xywh", ""),
                    "mask_encoding": "absent_good_NOT_GENERATED" if good else "binary_255_foreground_maps_to_class_id",
                    "lot_group_verified_capture": False, "mock_data": True, "production_approved": False})
            except (KeyError, ValueError, OSError) as exc:
                error("INVALID_CANONICAL_ROW", manifest, f"line {line}: {exc}")

    package = root / "fabric_synthetic_testset"
    manifest = package / "manifest.csv"
    if not manifest.is_file():
        error("MISSING_LEGACY_MANIFEST", manifest)
    else:
        aliases = {v: k for k, v in FABRICS.items()}
        for line, row in enumerate(csv_rows(manifest), 2):
            try:
                fabric = aliases[row["fabric_set"]]
                if row["class"] not in {"good", "defect"}:
                    raise ValueError("Unknown legacy class")
                good = row["class"] == "good"
                base = package / row["fabric_set"]
                image = scoped_path(root, base / ("synthetic_good" if good else "synthetic_defect"), row["filename"])
                if not info(image).get("readable"):
                    raise ValueError("Missing/unreadable legacy image")
                source = original(fabric, row["source_original"])
                mask = base / "defect_masks" / (image.stem + "_mask" + image.suffix) if not good else None
                if mask:
                    check_pair(image, mask, "legacy_excluded")
                legacy_rows.append({"image_path": image.relative_to(root).as_posix(), "mask_path": mask.relative_to(root).as_posix() if mask else "",
                    "fabric_id": fabric, "source_group": "source_sha256:" + info(source)["sha256"],
                    "legacy_label": row.get("defect_type", ""), "good": good, "canonical": False})
            except (KeyError, ValueError, OSError) as exc:
                error("INVALID_LEGACY_ROW", manifest, f"line {line}: {exc}")

    def duplicates(items, key, fields):
        grouped = defaultdict(list)
        for item in items:
            if item.get(key):
                grouped[item[key]].append({f: item[f] for f in fields})
        return [{key: value, "members": members} for value, members in sorted(grouped.items()) if len(members) > 1]
    raster = [v for v in inventory.values() if v.get("readable") is not None]
    image_dupes = duplicates(records, "image_sha256", ("image_path", "class_name", "source_group"))
    conflicts = [g for g in image_dupes if len({r["class_name"] for r in g["members"]}) > 1]
    if conflicts:
        error("IDENTICAL_IMAGE_CONFLICTING_LABELS", root)
    referenced_images = [r["image_path"] for r in records]
    referenced_masks = [r["mask_path"] for r in records if r["mask_path"]]
    if len(set(referenced_images)) != len(referenced_images) or len(set(referenced_masks)) != len(referenced_masks):
        error("DUPLICATE_CANONICAL_PAIR_REFERENCE", root)
    if len({r["sample_id"] for r in records}) != len(records):
        error("DUPLICATE_SAMPLE_ID", root)
    referenced = set(referenced_images + referenced_masks + [r["image_path"] for r in legacy_rows]
                     + [r["mask_path"] for r in legacy_rows if r["mask_path"]])
    orphaned = [v["path"] for v in raster if v["role"] not in {"original_copy", "contact_sheet"} and v["path"] not in referenced]
    if orphaned:
        error("UNREFERENCED_IMAGE_OR_MASK", root, str(orphaned))
    extra_good_masks = [p for p in inventory if "/masks/good/" in p.casefold()]
    if extra_good_masks:
        error("UNEXPECTED_GOOD_MASK_FILES", root, str(extra_good_masks))
    for fabric in FABRICS:
        found = {r["class_name"] for r in records if r["fabric_id"] == fabric}
        if found != set(CLASSES):
            error("INCOMPLETE_FABRIC_CLASS_COVERAGE", root / "fabrics" / fabric)
    existing = root / OUTPUT
    if existing.is_file() and existing.read_bytes() != csv_bytes(records):
        error("STALE_CANONICAL_MANIFEST_REFUSE_OVERWRITE", existing)

    source_groups = defaultdict(list)
    for item in records + legacy_rows:
        source_groups[item["source_group"]].append(item)
    reused = [{"source_group": key, "canonical_rows": sum("class_name" in v for v in values),
               "legacy_rows": sum("legacy_label" in v for v in values), "sample_count": len(values)}
              for key, values in sorted(source_groups.items()) if len(values) > 1]
    templates = [{**r, "template_id": json.dumps([r["source_sha256"], r["crop_box_xywh"]])}
                 for r in records if r["crop_box_xywh"]]
    subset_overlap = duplicates(records, "source_group", ("image_path", "declared_subset"))
    subset_overlap = [g for g in subset_overlap if len({m["declared_subset"] for m in g["members"]}) > 1]
    roles = Counter(v["role"] for v in inventory.values())
    source_fingerprint = hashlib.sha256(json.dumps(
        [{k: v[k] for k in ("path", "bytes", "sha256")} for v in inventory.values() if v["role"] != "generated_metadata"],
        sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    raster_dupes = duplicates(raster, "sha256", ("path", "role"))
    template_groups = duplicates(templates, "template_id", ("image_path", "class_name", "source_group"))
    canonical_pairs = {p["mask"]: p for p in pairs if p["family"] == "canonical"}
    csv_report = []
    for path in files:
        if path.suffix.lower() == ".csv":
            csv_report.append({"path": path.relative_to(root).as_posix(), "rows": len(csv_rows(path)), "sha256": sha_file(path)})
    return {"phase": 0, "label": LABEL, "disclaimer": DISCLAIMER,
        "status": "AUDIT_NEEDS_FIXES" if errors else "CANONICAL_READY_FOR_REVIEW_NOT_TRAINING_APPROVAL",
        "scope": "Data/Mock_Data ONLY", "path_base": "Data/Mock_Data", "taxonomy": dict(enumerate(CLASSES)),
        "physical_files": len(files), "source_files": sum(v["role"] != "generated_metadata" for v in inventory.values()),
        "source_inventory_sha256": source_fingerprint,
        "generated_metadata_files": roles["generated_metadata"], "raster_files": len(raster), "roles": dict(sorted(roles.items())),
        "inventory": list(inventory.values()), "csv_manifests": csv_report, "errors": errors,
        "unreadable_rasters": [r["path"] for r in raster if not r["readable"]], "orphaned_images_masks": orphaned,
        "canonical_dataset": "fabrics/", "canonical_candidate_valid": not errors, "canonical_rows": records,
        "canonical_sample_count": len(records), "canonical_good": sum(r["is_good"] for r in records),
        "canonical_defects": sum(not r["is_good"] for r in records),
        "per_fabric": {f: {"images": sum(r["fabric_id"] == f for r in records),
            "classes": dict(Counter(r["class_name"] for r in records if r["fabric_id"] == f))} for f in FABRICS},
        "per_class": {name: {"class_id": i, "images": sum(r["class_name"] == name for r in records),
            "source_groups": len({r["source_group"] for r in records if r["class_name"] == name}),
            "measured_foreground_pixels": sum(canonical_pairs.get(r["mask_path"], {}).get("foreground_pixels", 0)
                for r in records if r["class_name"] == name) if i else None} for i, name in enumerate(CLASSES)},
        "mask_pairs": {"all": len(pairs), "canonical": sum(p["family"] == "canonical" for p in pairs),
            "valid_binary_geometry": sum(p["valid_binary_geometry"] for p in pairs), "details": pairs,
            "source_mask_values_are_multiclass_ids": False, "good_masks_generated": False},
        "duplicate_raster_sha256": raster_dupes,
        "duplicate_raster_groups_count": len(raster_dupes),
        "duplicate_raster_extra_files": sum(len(g["members"]) - 1 for g in raster_dupes),
        "duplicate_canonical_images": image_dupes, "conflicting_image_label_groups": conflicts,
        "duplicate_canonical_image_groups_count": len(image_dupes),
        "shared_derivation_templates": template_groups, "shared_derivation_template_groups_count": len(template_groups),
        "canonical_source_groups": len({r["source_group"] for r in records}), "source_reuse": reused,
        "legacy_rows_excluded": legacy_rows, "legacy_class_labels": dict(Counter(r["legacy_label"] for r in legacy_rows if not r["good"])),
        "legacy_subset_source_overlap": subset_overlap, "legacy_subset_source_overlap_groups_count": len(subset_overlap),
        "capture_lot_provenance_verified": False, "split_created": False, "training_started": False,
        "masks_written": False, "thresholds_tuned": False, "production_approved": False, "next_phase_started": False,
        "model_metrics": {"recall": None, "precision": None, "f1": None, "iou": None, "dice": None},
        "manifest_csv_sha256": hashlib.sha256(csv_bytes(records)).hexdigest()}


def write_canonical(mock_root, report):
    if report["errors"] or not report["canonical_candidate_valid"]:
        raise ValueError("Audit errors block canonical publication")
    root = Path(mock_root).resolve()
    fresh = audit_mock(root)
    if fresh["errors"] or csv_bytes(fresh["canonical_rows"]) != csv_bytes(report["canonical_rows"]):
        raise ValueError("Stale or wrong-root audit; canonical publication refused")
    target = scoped_path(root, root, OUTPUT)
    content = csv_bytes(report["canonical_rows"])
    if target.exists():
        if target.read_bytes() != content:
            raise FileExistsError("Canonical v1 exists with different bytes; do not overwrite")
        return {"path": OUTPUT, "sha256": sha_file(target), "action": "EXISTING_IDENTICAL_UNCHANGED"}
    target.parent.mkdir(exist_ok=True)
    with target.open("xb") as stream:
        stream.write(content)
    return {"path": OUTPUT, "sha256": sha_file(target), "action": "CREATED_EXCLUSIVE"}

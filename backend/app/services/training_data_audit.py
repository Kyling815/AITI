"""Read-only Training Phase0 audit. No model, trainer, split generation or writes.

Counts declarations separately from physical files, unique bytes, real captures
and verified pixel labels. Folder names/filename hints are NOT human ground truth.
"""

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import stat
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
TARGET_CLASSES = ("background", "scratch", "stain", "stripe", "hole", "missing_fabric", "wrong_color",
                  "wrinkle", "spot", "broken_or_loose_yarn")
PARTITIONS = {"adapter_train": "development", "reference": "development", "development_only": "development",
    "reference_real_good": "development", "validation_good": "validation", "validation": "validation",
    "locked_good": "historical_locked", "locked": "historical_locked", "locked_test": "historical_locked",
    "company_real": "development", "company_synthetic_train": "development", "company_synthetic_test": "historical_locked"}


def sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def physical_data_files(root):
    """Inventory each physical file once; never recurse into compatibility links.

    On Windows a junction is not necessarily is_symlink(), so also inspect the
    reparse-point attribute. This keeps the legacy namespace out of counts.
    """
    for path in sorted(Path(root).iterdir()):
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
        if attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT or path.is_symlink():
            continue
        if path.is_dir():
            yield from physical_data_files(path)
        elif path.is_file():
            yield path


def member(root, value, *, bounded=False):
    if not value:
        return None
    path = Path(value)
    path = path.resolve() if path.is_absolute() else (root / path).resolve()
    if bounded and not path.is_relative_to(root.resolve()):
        raise ValueError("Data manifest path escapes its package: " + value)
    return path


def image_info(path):
    info = {"path": str(path), "sha256": sha_file(path)}
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            info.update(width=image.width, height=image.height, mode=image.mode,
                        exif_orientation=int(image.getexif().get(274, 1)))
        info["readable"] = True
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        info.update(readable=False, error_type=type(exc).__name__)
    return info


def mask_pair_info(image, mask):
    """Mask structure only, NOT annotation accuracy or detection quality."""
    result = {"image": str(image), "mask": str(mask), "valid_binary_geometry": False}
    if not image.is_file() or not mask.is_file():
        return {**result, "error": "missing image or mask"}
    try:
        with Image.open(image) as source:
            size = source.size
            orientation = source.getexif().get(274, 1)
        with Image.open(mask) as source:
            mask_size, mode = source.size, source.mode
            values = np.asarray(source)
            mask_orientation = source.getexif().get(274, 1)
        unique = sorted(int(x) for x in np.unique(values))
        valid = (size == mask_size and mode in {"1", "L", "P", "I", "I;16"}
                 and values.ndim == 2 and set(unique).issubset({0, 255}) and 255 in unique
                 and orientation == 1 and mask_orientation == 1)
        return {**result, "valid_binary_geometry": valid, "image_size": list(size), "mask_size": list(mask_size),
                "mask_mode": mode, "unique_values": unique, "foreground_pixels": int(np.count_nonzero(values)),
                "encoding": "binary_0_255_NOT_MULTICLASS_IDS", "human_accuracy_verified": False}
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        return {**result, "error": type(exc).__name__}


def source_leaks(rows):
    groups = defaultdict(lambda: {"partitions": set(), "sample_count": 0})
    for row in rows:
        source = row.get("source")
        partition = row.get("partition")
        if source and partition:
            key = (row.get("fabric", ""), source.casefold())
            groups[key]["partitions"].add(partition)
            groups[key]["sample_count"] += 1
    return [{"fabric": key[0], "source": key[1], "partitions": sorted(value["partitions"]),
             "rows": value["sample_count"]} for key, value in sorted(groups.items()) if len(value["partitions"]) > 1]


def group_leaks(rows, field):
    missing = sum(not row.get(field) for row in rows)
    if missing:
        return {"status": "UNVERIFIED_MISSING_CAPTURE_METADATA", "missing_rows": missing,
                "checked_conflicts": None, "note": "No ids inferred from folder lot_001 or generated split names"}
    normalized = [{"source": row[field], "partition": row.get("partition"), "fabric": row.get("fabric", "")} for row in rows]
    leaks = source_leaks(normalized)
    return {"status": "CONFLICTS" if leaks else "NO_DECLARED_ID_OVERLAP", "missing_rows": 0, "checked_conflicts": leaks,
            "note": "Declared ids only; acquisition provenance still needs human verification"}


def bbox_inventory(data):
    boxes, only_boxes, sources, errors = 0, 0, [], []
    for path in physical_data_files(data):
        if not path.is_file() or path.suffix.lower() not in {".json", ".xml", ".txt"}:
            continue
        try:
            if path.suffix.lower() == ".json":
                value = json.loads(path.read_text(encoding="utf-8-sig"))
                annotations = value.get("annotations", []) if isinstance(value, dict) else []
                bbox_rows = [row for row in annotations if isinstance(row, dict) and row.get("bbox")]
                if bbox_rows:
                    boxes += len(bbox_rows)
                    only_boxes += sum(not row.get("segmentation") for row in bbox_rows)
                    sources.append(str(path))
            elif path.suffix.lower() == ".xml":
                objects = ET.parse(path).getroot().findall(".//object/bndbox")
                boxes += len(objects)
                only_boxes += len(objects)
                if objects:
                    sources.append(str(path))
            elif path.parent.name.lower() in {"labels", "annotations"}:
                lines = path.read_text(encoding="utf-8").splitlines()
                for line in lines:
                    fields = line.split()
                    if len(fields) == 5 and all(re.fullmatch(r"[-+\d.eE]+", v) for v in fields):
                        boxes += 1
                        only_boxes += 1
                        sources.append(str(path))
        except (OSError, ValueError, ET.ParseError) as exc:
            errors.append({"path": str(path), "error_type": type(exc).__name__})
    return {"recognized_bbox_records": boxes, "bbox_only_records": only_boxes,
        "human_verified_bbox_only_records": 0, "annotation_files": sorted(set(sources)), "parse_errors": errors,
        "scope": "Recognized COCO/VOC/YOLO-style records under Data only; crop boxes, generator notes and model predictions are not human bbox ground truth"}


def database_annotation_inventory(path):
    if not path.is_file():
        return {"database_present": False, "human_pixel_annotation_schema_found": False}
    # No app/SQLAlchemy import or migrations. No DB/journal writes possible.
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        counts = {name: connection.execute('SELECT COUNT(*) FROM "' + name + '"').fetchone()[0]
                  for name in ("inspections", "detected_defects", "feedback") if name in tables}
        columns = {name: [row[1] for row in connection.execute('PRAGMA table_info("' + name + '")')]
                   for name in ("detected_defects", "feedback") if name in tables}
        return {"database_present": True, "read_only": True, "table_counts": counts, "columns": columns,
            "human_pixel_annotation_schema_found": False,
            "note": "DetectedDefect boxes are model output, feedback is inspection-level; neither is verified pixel/bbox ground truth"}
    finally:
        connection.close()


def audit(root):
    root = Path(root).resolve()
    data = root / "Data"
    if not data.is_dir():
        raise FileNotFoundError("Data directory required")
    files = sorted(physical_data_files(data))
    rasters = {str(p.resolve()): image_info(p.resolve()) for p in files if p.suffix.lower() in IMAGE_EXTENSIONS}
    hashes = defaultdict(list)
    for path, info in rasters.items():
        hashes[info["sha256"]].append(path)
    duplicate_groups = [{"sha256": digest, "paths": paths} for digest, paths in sorted(hashes.items()) if len(paths) > 1]
    normalized, manifests, mask_pairs = [], [], {}
    fabric_names = {}
    config = root / "config/company_demo_fabrics.json"
    if config.is_file():
        fabric_names = {value["source_name"]: key for key, value in json.loads(config.read_text(encoding="utf-8"))["fabrics"].items()}
    fabric_aliases = {alias.casefold(): key for name, key in fabric_names.items()
                      for alias in (name, "company_iqc_" + name, key)}
    for path in (p for p in files if p.suffix.lower() == ".csv"):
        rows = csv_rows(path)
        records = []
        for index, row in enumerate(rows):
            if {"subset", "quality", "file_path", "source_image"}.issubset(row):
                image = member(path.parent, row["file_path"], bounded=True)
                mask = member(path.parent, row.get("mask_path"), bounded=True)
                notes = row.get("notes", "").casefold()
                origin = "synthetic" if "synthetic" in notes else "derived_real_good_declared" if (
                    row["quality"] == "good" and "real-good crop" in notes) else "unverified"
                record = {"fabric": path.parent.name, "source": row["source_image"], "image": str(image),
                    "mask": str(mask) if mask else None, "label": "normal" if row["quality"] == "good" else "defect",
                    "class": row.get("defect_category") or None, "origin": origin,
                    "partition": PARTITIONS.get(row["subset"], "UNVERIFIED"), "declared_subset": row["subset"],
                    "family": "curated", "roll_id": row.get("roll_id"), "lot_id": row.get("lot_id"), "camera_id": row.get("camera_id")}
            elif {"fabric_set", "class", "filename", "source_original"}.issubset(row):
                package = member(path.parent, row["fabric_set"], bounded=True)
                image = member(package / ("synthetic_defect" if row["class"] == "defect" else "synthetic_good"), row["filename"], bounded=True)
                mask = package / "defect_masks" / (image.stem + "_mask" + image.suffix) if row["class"] == "defect" else None
                record = {"fabric": fabric_names.get(row["fabric_set"], row["fabric_set"]), "source": row["source_original"],
                    "image": str(image), "mask": str(mask) if mask else None, "label": "defect" if row["class"] == "defect" else "normal",
                    "class": row.get("defect_type") or None, "origin": "synthetic", "partition": "legacy_synthetic_unsplit",
                    "declared_subset": None, "family": "synthetic_package", "roll_id": row.get("roll_id"),
                    "lot_id": row.get("lot_id"), "camera_id": row.get("camera_id")}
            else:
                continue
            record.update(manifest=str(path), line=index + 2, human_pixel_label_verified=False)
            records.append(record)
            if record["mask"]:
                pair = (record["image"], record["mask"])
                mask_pairs[pair] = mask_pair_info(Path(pair[0]), Path(pair[1]))
        normalized.extend(records)
        manifests.append({"path": str(path), "sha256": sha_file(path), "rows": len(rows), "recognized_rows": len(records),
            "headers": sorted(rows[0]) if rows else [], "source_partition_conflicts": source_leaks(records)})
    by_path = {record["image"]: record for record in normalized}
    curated = [r for r in normalized if r["family"] == "curated"]
    synthetics = [r for r in normalized if r["origin"] == "synthetic"]
    by_class = Counter(r["class"] for r in synthetics if r["label"] == "defect")
    mask_paths = {r["mask"] for r in normalized if r["mask"]}
    raw_good = [p for p in rasters if any(segment in Path(p).as_posix().casefold()
                for segment in ("/real/", "/real_wanek_data/")) and Path(p).parent.name == "good"]
    raw_ng = [p for p in rasters if any(segment in Path(p).as_posix().casefold()
              for segment in ("/real/unclassified/defect/", "/real_wanek_data/unclassified/defect/"))]
    package_originals = [p for p in rasters if Path(p).parent.name == "original"]
    unaccounted = [p for p in rasters if p not in by_path and p not in mask_paths and p not in raw_good and p not in raw_ng and p not in package_originals]
    # Reconcile all metadata views without counting repeated CSV entries as new data.
    views, cross_catalog = [], list(curated)
    metadata = root / "storage/metadata"
    for folder_name in ("company_demo_manifests", "extended_dataset_manifests"):
        for path in sorted((metadata / folder_name).glob("*.csv")):
            rows = csv_rows(path)
            existing, masks, resolved = 0, 0, []
            for row in rows:
                image = member(root, row.get("image_path"))
                mask = member(root, row.get("mask_path"))
                existing += bool(image and image.is_file())
                masks += bool(mask and mask.is_file())
                canonical = by_path.get(str(image)) if image else None
                source = row.get("source_original") or (canonical["source"] if canonical else image.name if image else None)
                fabric = row.get("fabric_id") or (canonical["fabric"] if canonical else row.get("fabric_group", ""))
                fabric = fabric_aliases.get(fabric.casefold(), fabric)
                subset = row.get("split") or row.get("split_source")
                if image and image.is_file():
                    resolved.append({"source": source, "fabric": fabric, "partition": PARTITIONS.get(subset, subset),
                        "image": str(image), "sha256": rasters.get(str(image), {}).get("sha256")})
            # Digest collisions/duplicates across declared split roles are risks,
            # not proof that generated lot names are real capture provenance.
            byte_roles = defaultdict(set)
            for row in resolved:
                if row["sha256"]:
                    byte_roles[row["sha256"]].add(row["partition"])
            views.append({"path": str(path), "sha256": sha_file(path), "rows": len(rows), "existing_images": existing,
                "unique_existing_image_paths": len({r["image"] for r in resolved}),
                "missing_images": len(rows) - existing, "existing_masks": masks,
                "source_partition_conflicts": source_leaks(resolved),
                "duplicate_byte_cross_partition_groups": sum(len(v) > 1 for v in byte_roles.values()),
                "counting_policy": "view only; not added to physical/canonical sample totals"})
            if folder_name == "extended_dataset_manifests" and path.name == "company_all.csv":
                cross_catalog.extend(resolved)
    bbox = bbox_inventory(data)
    statuses = {}
    registry = metadata / "fabric_registry.json"
    if registry.is_file():
        statuses = {key: value["status"] for key, value in json.loads(registry.read_text(encoding="utf-8"))["fabrics"].items()}
    return {"training_phase": 0, "status": "BLOCKED BY DATA", "scope": "READ_ONLY_DATA_READINESS_NOT_TRAINING_OR_ACCEPTANCE",
        "file_inventory_policy": "Physical files only; directory symlinks/junction aliases are not traversed",
        "data_directory": str(data), "file_count": len(files), "extensions": dict(sorted(Counter(p.suffix.lower() or "<none>" for p in files).items())),
        "raster_files": len(rasters), "unreadable_rasters": [v for v in rasters.values() if not v["readable"]],
        "real_capture_inventory": {"declared_good_source_files": len(raw_good), "unique_good_source_hashes": len({rasters[p]["sha256"] for p in raw_good}),
            "unclassified_ng_image_level_files": len(raw_ng), "unique_unclassified_ng_hashes": len({rasters[p]["sha256"] for p in raw_ng}),
            "real_ng_verified_segmentation_masks": 0, "human_verified_real_good_empty_masks": 0,
            "note": "real/Good/NG labels are repository declarations, not verified capture or human pixel annotation attestations"},
        "derived_good_rows_declared_real": sum(r["origin"] == "derived_real_good_declared" for r in normalized),
        "package_original_copy_files": len(package_originals),
        "synthetic": {"canonical_sample_rows": len(synthetics), "unique_image_paths": len({r["image"] for r in synthetics}),
            "normal_rows": sum(r["label"] == "normal" for r in synthetics), "defect_rows": sum(r["label"] == "defect" for r in synthetics),
            "by_legacy_class_label": dict(sorted(by_class.items())), "curated_defect_class_counts": dict(sorted(Counter(r["class"] for r in curated if r["label"] == "defect").items()))},
        "masks": {"declared_unique_paths": len(mask_paths), "existing_files": sum(Path(p).is_file() for p in mask_paths),
            "synthetic_pair_count": len(mask_pairs), "valid_binary_geometry_pairs": sum(r["valid_binary_geometry"] for r in mask_pairs.values()),
            "invalid_pairs": [r for r in mask_pairs.values() if not r["valid_binary_geometry"]], "pair_details": list(mask_pairs.values()),
            "real_human_verified_masks": 0, "note": "Binary geometry checks do NOT prove semantic class IDs or real defect labels"},
        "bounding_boxes": {**bbox, "synthetic_notes_with_bbox_and_mask": sum(bool(r.get("notes") and 'bbox=' in r['notes']) for p in files if p.suffix.lower() == '.csv' for r in csv_rows(p)),
            "crop_boxes_are_defect_annotations": False},
        "class_readiness": {name: {"verified_real_pixel_labeled_images": 0, "ready_for_training": False} for name in TARGET_CLASSES},
        "supported_real_training_taxonomy": None, "enough_real_labels": False,
        "capture_group_provenance": {field: group_leaks(normalized, field) for field in ("roll_id", "lot_id", "camera_id")},
        "data_manifests": manifests, "metadata_views": views, "canonical_rows": normalized,
        "cross_catalog_source_partition_conflicts": source_leaks(cross_catalog),
        "curated_source_role_overlap": source_leaks([{**r, "partition": r["declared_subset"]} for r in curated]),
        "missing_canonical_images": sorted({r["image"] for r in normalized if not Path(r["image"]).is_file()}),
        "duplicate_hash_groups": duplicate_groups, "duplicate_hash_extra_files": sum(len(r['paths']) - 1 for r in duplicate_groups),
        "unaccounted_rasters": unaccounted, "raster_metadata": list(rasters.values()),
        "database_annotation_inventory": database_annotation_inventory(root/'storage/app.db'),
        "exclusions": ["All synthetic defects/masks", "Historical/postmortem/legacy locked sets as fresh evidence", "Unverified NG filenames as class ground truth",
            "Crop boxes/montages/model-detected boxes as human labels", "Missing external dataset files mentioned only in manifests", "Untrained Phase17 research probe"],
        "training_performed": False, "dataset_or_split_written": False, "production_activation": False,
        "registry_fabric_statuses": statuses, "fp16_status": "REJECTED_NO_DEPLOYMENT_FALLBACK",
        "model_metrics": {"recall": None, "precision": None, "f1": None, "iou": None, "dice": None},
        "next_training_phase_started": False}

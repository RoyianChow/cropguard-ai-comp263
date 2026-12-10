"""Prepare one reproducible, duplicate-aware split shared by every experiment.

The real dataset is supplied by the group. This module never downloads a dataset
or assumes class names. Hashes detect exact decoded-RGB duplicates, not arbitrary
augmentations; a complete source-family CSV is needed for already augmented data.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import struct
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, UnidentifiedImageError

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp"})
REQUIRED_MANIFEST_FIELDS = ("path", "label", "class_index", "split", "group_id", "sha256")
MANIFEST_FIELDS = ("path", "relative_path", "label", "class_index", "split", "group_id", "sha256")
SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


class DatasetError(ValueError):
    """The input data cannot safely produce or verify the requested split."""


class _DisjointGroups:
    """Join source families linked by an exact duplicate without leaking siblings."""

    def __init__(self) -> None:
        self.parents: dict[str, str] = {}

    def find(self, value: str) -> str:
        self.parents.setdefault(value, value)
        if self.parents[value] != value:
            self.parents[value] = self.find(self.parents[value])
        return self.parents[value]

    def union(self, left: str, right: str) -> None:
        first, second = sorted((self.find(left), self.find(right)))
        self.parents[second] = first


def decoded_rgb_sha256(path: Path) -> str:
    """Hash dimensions and unresized RGB pixels, independent of file metadata."""
    try:
        with Image.open(path) as source:
            if getattr(source, "n_frames", 1) != 1:
                raise DatasetError(f"Animated/multi-frame images are unsupported: {path}")
            rgb = source.convert("RGB")
            rgb.load()
            digest = hashlib.sha256(struct.pack(">II", *rgb.size))
            digest.update(rgb.tobytes())
            return digest.hexdigest()
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise DatasetError(f"Cannot decode image {path}: {exc}") from exc


def _images(folder: Path) -> list[Path]:
    return sorted(
        (p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.as_posix(),
    )


def _read_groups(group_csv: Path, root: Path) -> dict[str, str]:
    """Read strict root-relative paths; all selected images must have a family."""
    groups: dict[str, str] = {}
    with group_csv.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"path", "group_id"}.issubset(reader.fieldnames or []):
            raise DatasetError("Group CSV must have path and group_id columns.")
        for number, row in enumerate(reader, start=2):
            raw_path = (row.get("path") or "").strip().replace("\\", "/")
            group = (row.get("group_id") or "").strip()
            relative = PurePosixPath(raw_path)
            if not raw_path or relative.is_absolute() or ".." in relative.parts or ":" in raw_path:
                raise DatasetError(f"Group CSV line {number}: path must be relative to data_dir.")
            if not group:
                raise DatasetError(f"Group CSV line {number}: group_id is empty.")
            candidate = (root / Path(*relative.parts)).resolve()
            if not candidate.is_relative_to(root):
                raise DatasetError(f"Group CSV line {number}: path escapes data_dir.")
            key = candidate.as_posix()
            if key in groups:
                raise DatasetError(f"Group CSV repeats an image path on line {number}: {raw_path}")
            groups[key] = "source:" + group
    return groups


def _fingerprint(rows: list[dict[str, Any]]) -> str:
    # Omit absolute paths so a verified copy of the data can be relocated.
    normalized = [
        {key: str(row[key]) for key in REQUIRED_MANIFEST_FIELDS if key != "path"}
        for row in rows
    ]
    normalized.sort(key=lambda row: (int(row["class_index"]), row["sha256"]))
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _assign_groups(groups: dict[str, list[dict[str, Any]]], rng: random.Random) -> dict[str, str]:
    """Greedily balance image counts while keeping whole families together."""
    if len(groups) < 3:
        raise DatasetError("Each class needs at least 3 independent groups for train/validation/test.")
    ordered = list(sorted(groups))
    rng.shuffle(ordered)
    ordered.sort(key=lambda group: -len(groups[group]))  # stable randomized tie order
    total = sum(len(images) for images in groups.values())
    targets = {split: total * fraction for split, fraction in SPLIT_RATIOS.items()}
    counts = dict.fromkeys(SPLIT_RATIOS, 0)
    assigned: dict[str, str] = {}
    for index, group in enumerate(ordered):
        empty = [split for split, count in counts.items() if not count]
        remaining = len(ordered) - index
        choices = empty if remaining == len(empty) else list(SPLIT_RATIOS)
        split = max(choices, key=lambda name: targets[name] - counts[name])
        assigned[group] = split
        counts[split] += len(groups[group])
    return assigned


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def prepare_dataset(
    data_dir: Path,
    output_dir: Path,
    classes: list[str] | None = None,
    seed: int = 42,
    group_csv: Path | None = None,
    expected_classes: int | None = 21,
    overwrite: bool = False,
    max_per_class: int | None = None,
) -> dict[str, Any]:
    """Audit class folders and write a deterministic 70/15/15 split manifest.

    ``data_dir`` must directly contain the selected class folders, not train/test
    folders. ``classes`` determines the class-index order; otherwise folder names
    are sorted. A source-family CSV has ``path,group_id`` columns and must cover
    every selected image, including exact duplicates. Group IDs are global.

    Original images are never modified. Re-preparing an identical manifest is
    allowed; changing an existing split requires explicit ``overwrite=True``.
    That option invalidates previous experiment results and must be used before
    any final test evaluation, never to search for a better test split.

    ``max_per_class`` subsamples complete groups up to the cap, using a seeded
    random group order. Oversized groups are excluded, never sliced. Counts can
    fall below the cap; this is group sampling rather than uniform image sampling.
    """
    root, destination = Path(data_dir).resolve(), Path(output_dir).resolve()
    if not root.is_dir():
        raise DatasetError(f"Dataset directory does not exist: {root}")
    selected = classes if classes is not None else sorted(
        p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".") and _images(p)
    )
    if len(selected) != len(set(selected)) or len(selected) < 2:
        raise DatasetError("Select at least two distinct class folder names.")
    if expected_classes is not None and len(selected) != expected_classes:
        raise DatasetError(f"Expected {expected_classes} selected classes, found {len(selected)}.")
    if max_per_class is not None and max_per_class < 3:
        raise DatasetError("max_per_class must be at least 3.")
    provided_groups = _read_groups(Path(group_csv), root) if group_csv else {}
    links = _DisjointGroups()
    records: list[dict[str, Any]] = []
    group_labels: dict[str, str] = {}
    hashes: dict[str, dict[str, Any]] = {}
    seen_paths: set[str] = set()
    raw_counts: Counter[str] = Counter()
    for class_index, label in enumerate(selected):
        if not label or Path(label).name != label or label in {".", ".."}:
            raise DatasetError(f"Class must be a direct folder name: {label!r}")
        class_dir = (root / label).resolve()
        if not class_dir.is_relative_to(root) or not class_dir.is_dir():
            raise DatasetError(f"Invalid class folder: {label}")
        paths = _images(class_dir)
        if not paths:
            raise DatasetError(f"Class contains no supported images: {label}")
        for original in paths:
            path = original.resolve()
            if not path.is_relative_to(root):
                raise DatasetError(f"Image symlink escapes data_dir: {original}")
            key = path.as_posix()
            if key in seen_paths:
                raise DatasetError(f"Image path appears more than once: {path}")
            seen_paths.add(key)
            if group_csv and key not in provided_groups:
                raise DatasetError(f"Group CSV does not cover image: {path.relative_to(root)}")
            digest = decoded_rgb_sha256(path)
            group = provided_groups[key] if group_csv else "image:" + digest
            if group in group_labels and group_labels[group] != label:
                raise DatasetError(f"Source group {group!r} contains conflicting class labels.")
            group_labels[group] = label
            links.find(group)
            record = {
                "path": key, "relative_path": path.relative_to(root).as_posix(),
                "label": label, "class_index": class_index,
                "group_id": group, "sha256": digest,
            }
            if digest in hashes:
                previous = hashes[digest]
                if previous["label"] != label:
                    raise DatasetError(
                        f"Identical image pixels have conflicting labels {previous['label']!r} and {label!r}: "
                        f"{previous['path']} / {path}"
                    )
                links.union(group, previous["group_id"])
            else:
                hashes[digest] = record
            records.append(record)
            raw_counts[label] += 1

    # Resolve after every union: duplicate links can connect entire source families.
    for record in records:
        record["group_id"] = links.find(record["group_id"])
    all_unique = list(hashes.values())
    groups_by_label: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for record in all_unique:
        groups_by_label[record["label"]][record["group_id"]].append(record)
    input_group_counts = {label: len(groups_by_label[label]) for label in selected}
    unique_before_counts = Counter(record["label"] for record in all_unique)
    excluded: list[dict[str, Any]] = []
    if max_per_class is not None:
        for label in selected:
            group_order = sorted(groups_by_label[label])
            random.Random(f"sample:{seed}:{label}").shuffle(group_order)
            sampled: dict[str, list[dict[str, Any]]] = {}
            count = 0
            for group in group_order:
                members = groups_by_label[label][group]
                if count + len(members) <= max_per_class:
                    sampled[group] = members
                    count += len(members)
                else:
                    excluded.extend({
                        "path": row["path"], "label": label, "group_id": group,
                        "sha256": row["sha256"], "reason": "max_per_class whole-group sampling",
                    } for row in members)
            groups_by_label[label] = sampled
    unique = [row for label in selected for members in groups_by_label[label].values() for row in members]
    rng = random.Random(seed)
    assignments: dict[str, str] = {}
    for label in selected:
        try:
            assignments.update(_assign_groups(groups_by_label[label], rng))
        except DatasetError as exc:
            raise DatasetError(f"Class {label!r}: {exc}") from exc
    for record in unique:
        record["split"] = assignments[record["group_id"]]
    unique.sort(key=lambda record: (record["class_index"], record["path"]))
    duplicates = [
        {"kept_path": hashes[row["sha256"]]["path"], "removed_path": row["path"],
         "label": row["label"], "sha256": row["sha256"], "group_id": row["group_id"]}
        for row in records if row is not hashes[row["sha256"]]
    ]
    fingerprint = _fingerprint(unique)
    manifest_path = destination / "manifest.csv"
    if manifest_path.exists() and not overwrite:
        existing = load_manifest(manifest_path)
        if _fingerprint(existing) != fingerprint:
            raise DatasetError(
                "An existing manifest would change. Use a new output directory or explicitly overwrite "
                "before running experiments; previous results would no longer match."
            )
    warnings = [
        "Exact RGB hashes do not detect resized, cropped, rotated, recompressed, or other near-duplicate images.",
        "Review source-image families before training; online augmentation must apply only after the split to training data.",
    ]
    if not group_csv:
        warnings.append("No source-family CSV supplied. Already augmented datasets require a complete family CSV before use.")
    class_counts: dict[str, Any] = {}
    for label in selected:
        class_rows = [row for row in unique if row["label"] == label]
        class_counts[label] = {
            "raw": raw_counts[label], "unique_before_sampling": unique_before_counts[label],
            "unique": len(class_rows), "groups_before_sampling": input_group_counts[label],
            "groups": len(groups_by_label[label]),
            **{split: sum(row["split"] == split for row in class_rows) for split in SPLIT_RATIOS},
        }
    summary = {
        "data_dir": str(root), "seed": seed, "classes": list(selected),
        "n_classes": len(selected), "raw_images": len(records), "unique_images": len(unique),
        "unique_images_before_sampling": len(all_unique), "max_per_class": max_per_class,
        "images_excluded_by_cap": len(excluded),
        "duplicates_removed": len(duplicates), "target_ratios": SPLIT_RATIOS,
        "split_counts": {split: sum(row["split"] == split for row in unique) for split in SPLIT_RATIOS},
        "class_counts": class_counts, "group_csv_supplied": group_csv is not None,
        "duplicate_control": "source_family_csv_and_exact_duplicates" if group_csv else "exact_duplicates_only",
        "group_csv": str(Path(group_csv).resolve()) if group_csv else None,
        "manifest_fingerprint": fingerprint, "hash_definition": "SHA256(width,height,decoded RGB pixels)",
        "warnings": warnings,
    }
    destination.mkdir(parents=True, exist_ok=True)
    _write_csv(manifest_path, MANIFEST_FIELDS, unique)
    _write_csv(destination / "duplicates.csv", ("kept_path", "removed_path", "label", "sha256", "group_id"), duplicates)
    _write_csv(destination / "excluded.csv", ("path", "label", "group_id", "sha256", "reason"), excluded)
    (destination / "classes.json").write_text(json.dumps(list(selected), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (destination / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def load_manifest(manifest_path: Path) -> list[dict[str, str]]:
    """Read rows without TensorFlow; values including class_index remain strings."""
    with Path(manifest_path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(REQUIRED_MANIFEST_FIELDS).issubset(reader.fieldnames or []):
            raise DatasetError("Manifest is missing required columns: " + ", ".join(REQUIRED_MANIFEST_FIELDS))
        rows = list(reader)
    if not rows:
        raise DatasetError("Manifest is empty.")
    return rows


def verify_manifest(manifest_path: Path) -> dict[str, Any]:
    """Rehash data and reject altered files, duplicate leakage, or split changes."""
    path = Path(manifest_path)
    rows = load_manifest(path)
    labels: dict[str, int] = {}
    indices: dict[int, str] = {}
    groups: dict[str, tuple[str, str]] = {}
    hashes: dict[str, str] = {}
    paths: set[str] = set()
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for number, row in enumerate(rows, start=2):
        if any(row.get(field) in (None, "") for field in REQUIRED_MANIFEST_FIELDS):
            raise DatasetError(f"Manifest line {number} has missing values.")
        label, split, group = row["label"], row["split"], row["group_id"]
        if split not in SPLIT_RATIOS:
            raise DatasetError(f"Unknown split {split!r} on line {number}.")
        try:
            index = int(row["class_index"])
        except ValueError as exc:
            raise DatasetError(f"Invalid class_index on line {number}.") from exc
        if index < 0 or labels.get(label, index) != index or indices.get(index, label) != label:
            raise DatasetError("Class indices and labels are not a one-to-one mapping.")
        labels[label], indices[index] = index, label
        if group in groups and groups[group] != (label, split):
            raise DatasetError(f"Group {group!r} crosses labels or splits.")
        groups[group] = (label, split)
        image_path = Path(row["path"])
        if not image_path.is_absolute():
            image_path = path.parent / image_path
        image_path = image_path.resolve()
        if not image_path.is_file():
            raise DatasetError(f"Image file does not exist: {image_path}")
        if str(image_path) in paths:
            raise DatasetError(f"Manifest repeats image path: {image_path}")
        paths.add(str(image_path))
        actual = decoded_rgb_sha256(image_path)
        if actual != row["sha256"]:
            raise DatasetError(f"Image content changed since preparation: {image_path}")
        if actual in hashes:
            raise DatasetError(f"Manifest contains duplicate image pixels: {hashes[actual]} / {image_path}")
        hashes[actual] = str(image_path)
        counts[label][split] += 1
    if sorted(indices) != list(range(len(indices))):
        raise DatasetError("Class indices must be contiguous, starting at zero.")
    for label, splits in counts.items():
        if any(splits[split] == 0 for split in SPLIT_RATIOS):
            raise DatasetError(f"Class {label!r} is absent from one or more splits.")
    ordered_classes = [indices[index] for index in range(len(indices))]
    class_path = path.parent / "classes.json"
    if class_path.exists() and json.loads(class_path.read_text(encoding="utf-8")) != ordered_classes:
        raise DatasetError("classes.json does not agree with the manifest.")
    fingerprint = _fingerprint(rows)
    summary_path = path.parent / "dataset_summary.json"
    if summary_path.exists():
        recorded = json.loads(summary_path.read_text(encoding="utf-8"))
        if recorded.get("manifest_fingerprint") != fingerprint:
            raise DatasetError("Manifest changed since preparation; dataset_summary.json fingerprint differs.")
    return {
        "verified": True, "images": len(rows), "classes": ordered_classes,
        "groups": len(groups), "manifest_fingerprint": fingerprint,
        "split_counts": {split: sum(row["split"] == split for row in rows) for split in SPLIT_RATIOS},
    }


def rebase_manifest(manifest_path: Path, new_data_dir: Path, output_path: Path) -> dict[str, Any]:
    """Point an existing split at relocated images without resampling any data.

    The image tree under ``new_data_dir`` must preserve the original relative
    paths. Source images may already have moved. Every destination image is
    rehashed before anything is written. Ordered classes and dataset summary
    are copied next to the output manifest; original duplicate/exclusion audit
    CSVs remain at their original location. Both Windows and POSIX original
    path strings can be rebased on either platform.
    """
    source = Path(manifest_path).resolve()
    destination = Path(output_path).resolve()
    root = Path(new_data_dir).resolve()
    if not root.is_dir():
        raise DatasetError(f"New dataset directory does not exist: {root}")
    rows = load_manifest(source)
    summary_path = source.parent / "dataset_summary.json"
    classes_path = source.parent / "classes.json"
    if not summary_path.is_file() or not classes_path.is_file():
        raise DatasetError("Rebasing requires the original classes.json and dataset_summary.json beside the manifest.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    classes = json.loads(classes_path.read_text(encoding="utf-8"))
    fingerprint = _fingerprint(rows)
    if summary.get("manifest_fingerprint") != fingerprint:
        raise DatasetError("Source manifest fingerprint differs from dataset_summary.json.")
    old_root = str(summary.get("data_dir", "")).replace("\\", "/")
    for row in rows:
        relative_text = row.get("relative_path")
        if not relative_text:
            # Legacy manifests did not save relative_path. Normalize separators
            # using a pure path so Windows source paths also work on Colab/Linux.
            if not old_root:
                raise DatasetError("Cannot rebase a legacy manifest without its original data_dir.")
            try:
                relative_text = PurePosixPath(row["path"].replace("\\", "/")).relative_to(PurePosixPath(old_root)).as_posix()
            except ValueError as exc:
                raise DatasetError(f"Image is outside the original data_dir: {row['path']}") from exc
        relative_text = relative_text.replace("\\", "/")
        relative = PurePosixPath(relative_text)
        if not relative_text or relative.is_absolute() or ".." in relative.parts or ":" in relative_text:
            raise DatasetError(f"Unsafe relative image path: {relative_text!r}")
        new_path = (root / Path(*relative.parts)).resolve()
        if not new_path.is_relative_to(root):
            raise DatasetError(f"Rebased image escapes the new data directory: {relative_text}")
        row["path"], row["relative_path"] = new_path.as_posix(), relative.as_posix()
    summary["data_dir"] = str(root)
    # Absolute source-family CSV references are provenance, not needed to consume
    # the existing split. Preserve the original field for reproducibility.
    for existing in (destination, destination.parent / "dataset_summary.json"):
        if existing.exists():
            current = (_fingerprint(load_manifest(existing)) if existing == destination
                       else json.loads(existing.read_text(encoding="utf-8")).get("manifest_fingerprint"))
            if current != fingerprint:
                raise DatasetError(f"Rebase destination contains a different dataset split: {existing}")
    # Verify the full candidate and class mapping before publishing any files.
    with tempfile.TemporaryDirectory(prefix="cropguard-rebase-") as temporary:
        staging = Path(temporary)
        _write_csv(staging / "manifest.csv", MANIFEST_FIELDS, rows)
        (staging / "classes.json").write_text(json.dumps(classes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (staging / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        verified = verify_manifest(staging / "manifest.csv")
        destination.parent.mkdir(parents=True, exist_ok=True)
        _write_csv(destination, MANIFEST_FIELDS, rows)
        for filename in ("classes.json", "dataset_summary.json"):
            (destination.parent / filename).write_bytes((staging / filename).read_bytes())
    return {**verified, "manifest_path": str(destination), "data_dir": str(root)}

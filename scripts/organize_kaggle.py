"""Organize the approved Kaggle dataset without trusting its original split.

Only Apple, Grape, Potato and Tomato classes are copied. Original-image UUIDs
join augmented siblings into source families. The ZIP repeats its whole tree
under two root spellings; equal duplicate entries are collapsed, never counted
as independent examples. Physical-leaf identity is not established by UUIDs.

Usage:
    python scripts/organize_kaggle.py --source dataset.zip --output data/leaf21
    python scripts/organize_kaggle.py --source extracted_folder --output data/leaf21
    python scripts/organize_kaggle.py --source dataset.zip --metadata-only

No sampling is performed here. Apply the project's whole-group cap during the
prepare step, passing the generated source_groups.csv as --groups.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import tempfile
import zipfile
import zlib
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable


DATASET = "vipoooool/new-plant-diseases-dataset"
CLASS_FILE = Path(__file__).resolve().parents[1] / "configs" / "classes.json"
UUID_RE = re.compile(
    r"^([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12})___.+\.(?:jpe?g|png)$", re.I
)
CROPS = {"Apple", "Grape", "Potato", "Tomato"}


@dataclass(frozen=True)
class Entry:
    name: str
    size: int
    crc32: int


def crc_file(path: Path) -> int:
    """Compute CRC for duplicate verification without loading a whole file."""
    checksum = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum = zlib.crc32(block, checksum)
    return checksum & 0xFFFFFFFF


def build_plan(entries: Iterable[Entry], classes: list[str]) -> tuple[list[dict], dict]:
    """Validate all selected paths and group identities before any extraction."""
    if len(classes) != 21 or len(set(classes)) != 21:
        raise ValueError("Expected exactly 21 unique approved classes.")
    allowed = set(classes)
    kept: dict[str, dict] = {}
    uuid_labels: dict[str, str] = {}
    family_splits: dict[str, set[str]] = defaultdict(set)
    audit: list[dict] = []
    for entry in sorted(entries, key=lambda row: row.name):
        path = PurePosixPath(entry.name.replace("\\", "/"))
        if len(path.parts) < 3:
            continue
        label = path.parts[-2]
        if label.split("___", 1)[0] not in CROPS:
            continue
        if label not in allowed:
            raise ValueError(f"Unexpected class under a selected crop: {label}")
        if path.is_absolute() or ".." in path.parts or ":" in str(path):
            raise ValueError(f"Unsafe archive path: {entry.name}")
        source_split = path.parts[-3]
        if source_split not in {"train", "valid"}:
            raise ValueError(f"Expected a train/valid class directory: {entry.name}")
        match = UUID_RE.fullmatch(path.name)
        if not match:
            raise ValueError(f"Unknown source-family filename; cannot split safely: {entry.name}")
        uuid = match.group(1).lower()
        if uuid in uuid_labels and uuid_labels[uuid] != label:
            raise ValueError(f"UUID {uuid} crosses labels: {uuid_labels[uuid]} and {label}")
        uuid_labels[uuid] = label
        family_splits[uuid].add(source_split)
        relative = f"{label}/{path.name}"
        # Casefold detects collisions on Windows, while preserving source spelling.
        key = relative.casefold()
        row = {
            "path": relative,
            "label": label,
            "group_id": f"{DATASET}:uuid:{uuid}",
            "source_uuid": uuid,
            "source_split": source_split,
            "source_entry": entry.name,
            "bytes": entry.size,
            "crc32": entry.crc32,
        }
        if key in kept:
            first = kept[key]
            if (first["bytes"], first["crc32"]) != (entry.size, entry.crc32):
                raise ValueError(f"Conflicting bytes for duplicate output path: {relative}")
            if first["path"] != relative:
                raise ValueError(f"Case-only filename collision requires review: {relative}")
            audit.append({**row, "action": "duplicate_archive_copy", "kept_source_entry": first["source_entry"]})
        else:
            kept[key] = row
            audit.append({**row, "action": "selected", "kept_source_entry": entry.name})
    plan = sorted(kept.values(), key=lambda row: row["path"])
    counts = Counter(row["label"] for row in plan)
    missing = allowed - counts.keys()
    if missing:
        raise ValueError(f"Missing approved classes: {sorted(missing)}")
    report = {
        "dataset": DATASET,
        "images": len(plan),
        "classes": classes,
        "class_counts": dict(sorted(counts.items())),
        "source_uuid_families": len(uuid_labels),
        "uuid_families_crossing_original_train_valid": sum(len(splits) > 1 for splits in family_splits.values()),
        "duplicate_archive_entries_collapsed": len(audit) - len(plan),
        "grouping": "original-image UUID, not physical-leaf identity",
        "sampling": "none; apply max_per_class during prepare",
        "original_split_usage": "combined; create fresh grouped training/validation/test splits",
        "limitation": "Different photographs of the same leaf can have different UUIDs. UUID grouping controls known augmentation families but does not prove physical-leaf independence.",
        "audit": audit,
    }
    return plan, report


def write_csv(path: Path, fields: list[str], rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def organize(source: Path, output: Path | None, metadata_only: bool = False) -> dict:
    """Copy selected images and export provenance; safe to resume unchanged input."""
    source = source.resolve()
    classes = json.loads(CLASS_FILE.read_text(encoding="utf-8"))
    is_zip = source.is_file() and zipfile.is_zipfile(source)
    if not is_zip and not source.is_dir():
        raise ValueError("Source must be an extracted dataset directory or a complete ZIP.")
    if not metadata_only and output is None:
        raise ValueError("--output is required unless --metadata-only is used.")
    if output is not None:
        output = output.resolve()
        if source.is_dir() and (output == source or output.is_relative_to(source)):
            raise ValueError("Output must be separate from the extracted source directory.")

    with zipfile.ZipFile(source) if is_zip else nullcontext() as archive:
        if archive is not None:
            entries = [Entry(info.filename, info.file_size, info.CRC)
                       for info in archive.infolist() if not info.is_dir()]
        else:
            entries = [Entry(path.relative_to(source).as_posix(), path.stat().st_size, crc_file(path))
                       for path in source.rglob("*") if path.is_file()
                       and path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        plan, report = build_plan(entries, classes)
        audit = report.pop("audit")
        report["source"] = str(source)
        if metadata_only:
            return report
        assert output is not None
        expected = {row["path"].casefold() for row in plan}
        if output.exists():
            unexpected = [p.relative_to(output).as_posix() for p in output.rglob("*")
                          if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                          and p.relative_to(output).as_posix().casefold() not in expected]
            if unexpected:
                raise ValueError(f"Output contains images outside this plan: {unexpected[:5]}")
        output.mkdir(parents=True, exist_ok=True)
        for index, row in enumerate(plan, 1):
            target = output.joinpath(*PurePosixPath(row["path"]).parts)
            if not target.resolve().is_relative_to(output):
                raise ValueError(f"Output path escapes its root: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.stat().st_size != row["bytes"] or crc_file(target) != row["crc32"]:
                    raise ValueError(f"Existing output differs from source; refusing overwrite: {target}")
            else:
                # Named temporary file plus atomic replacement avoids partial image files.
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix=".partial") as temp:
                    temporary = Path(temp.name)
                    source_file = archive.open(row["source_entry"]) if archive else (source / row["source_entry"]).open("rb")
                    with source_file:
                        shutil.copyfileobj(source_file, temp)
                if temporary.stat().st_size != row["bytes"] or crc_file(temporary) != row["crc32"]:
                    temporary.unlink(missing_ok=True)
                    raise ValueError(f"Extracted bytes failed validation: {row['source_entry']}")
                temporary.replace(target)
            if index % 5000 == 0:
                print(f"Organized {index}/{len(plan)} images", flush=True)
        write_csv(output / "source_groups.csv", ["path", "group_id"], plan)
        write_csv(output / "source_audit.csv", ["path", "label", "group_id", "source_uuid", "source_split", "source_entry", "bytes", "crc32", "action", "kept_source_entry"], audit)
        report["output"] = str(output)
        (output / "organization_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(organize(args.source, args.output, args.metadata_only), indent=2))


if __name__ == "__main__":
    main()

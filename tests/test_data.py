"""Synthetic fixtures verify splitting mechanics; these are not model results."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image, PngImagePlugin

from leaf_project.data import DatasetError, load_manifest, prepare_dataset, rebase_manifest, verify_manifest


class DatasetPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = self.root / "images"
        for class_index, label in enumerate(["healthy", "disease"]):
            folder = self.data / label
            folder.mkdir(parents=True)
            for index in range(20):
                Image.new("RGB", (8, 8), (class_index * 120, index * 10, 35)).save(folder / f"{index:02}.png")
        self.output = self.root / "prepared"

    def tearDown(self):
        self.temporary.cleanup()

    def prepare(self, **kwargs):
        return prepare_dataset(self.data, self.output, expected_classes=2, **kwargs)

    def write_groups(self, group_for):
        path = self.root / "groups.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["path", "group_id"])
            writer.writeheader()
            for image in sorted(self.data.rglob("*.png")):
                relative = image.relative_to(self.data)
                writer.writerow({"path": relative.as_posix(), "group_id": group_for(relative)})
        return path

    def rewrite_manifest(self, rows):
        path = self.output / "manifest.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_default_requires_21_classes(self):
        with self.assertRaisesRegex(DatasetError, "Expected 21"):
            prepare_dataset(self.data, self.output)

    def test_shared_split_is_reproducible_balanced_and_disjoint(self):
        first = self.prepare(seed=17)
        original = (self.output / "manifest.csv").read_bytes()
        second = self.prepare(seed=17)
        self.assertEqual(original, (self.output / "manifest.csv").read_bytes())
        self.assertEqual(first["manifest_fingerprint"], second["manifest_fingerprint"])
        self.assertEqual(first["split_counts"], {"train": 28, "validation": 6, "test": 6})
        verified = verify_manifest(self.output / "manifest.csv")
        self.assertTrue(verified["verified"])
        self.assertEqual(verified["images"], 40)
        rows = load_manifest(self.output / "manifest.csv")
        sets = {split: {r["sha256"] for r in rows if r["split"] == split} for split in first["split_counts"]}
        self.assertFalse(sets["train"] & sets["test"])
        self.assertFalse(sets["validation"] & sets["test"])

    def test_decoded_duplicates_are_removed_even_with_different_metadata(self):
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("copy", "metadata differs")
        with Image.open(self.data / "healthy" / "00.png") as image:
            image.save(self.data / "healthy" / "copy.png", pnginfo=metadata)
        summary = self.prepare()
        self.assertEqual(summary["raw_images"], 41)
        self.assertEqual(summary["unique_images"], 40)
        self.assertEqual(summary["duplicates_removed"], 1)
        with (self.output / "duplicates.csv").open(newline="", encoding="utf-8") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 1)

    def test_duplicate_pixels_with_different_labels_fail(self):
        (self.data / "disease" / "wrong.png").write_bytes((self.data / "healthy" / "00.png").read_bytes())
        with self.assertRaisesRegex(DatasetError, "conflicting.*labels"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_source_families_stay_in_one_split(self):
        groups = self.write_groups(lambda p: f"{p.parent.name}-{int(p.stem) // 2}")
        self.prepare(group_csv=groups)
        rows = load_manifest(self.output / "manifest.csv")
        split_by_group = {}
        for row in rows:
            self.assertEqual(split_by_group.setdefault(row["group_id"], row["split"]), row["split"])
        self.assertEqual(len(split_by_group), 20)
        self.assertTrue(verify_manifest(self.output / "manifest.csv")["verified"])

    def test_duplicate_links_merge_entire_source_families(self):
        # 00 and 02 link families 0 and 1; their unique siblings 01 and 03
        # must then stay together despite originally distinct family IDs.
        (self.data / "healthy" / "02.png").write_bytes((self.data / "healthy" / "00.png").read_bytes())
        groups = self.write_groups(lambda p: f"{p.parent.name}-{int(p.stem) // 2}")
        self.prepare(group_csv=groups)
        selected = [r for r in load_manifest(self.output / "manifest.csv") if r["label"] == "healthy" and Path(r["path"]).stem in {"00", "01", "03"}]
        self.assertEqual(len({r["group_id"] for r in selected}), 1)
        self.assertEqual(len({r["split"] for r in selected}), 1)

    def test_group_csv_requires_complete_coverage(self):
        groups = self.write_groups(lambda p: p.as_posix())
        lines = groups.read_text(encoding="utf-8").splitlines()
        groups.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(DatasetError, "does not cover"):
            self.prepare(group_csv=groups)

    def test_group_cannot_cross_class_labels(self):
        groups = self.write_groups(lambda p: p.stem)
        with self.assertRaisesRegex(DatasetError, "conflicting class labels"):
            self.prepare(group_csv=groups)

    def test_three_independent_groups_required(self):
        groups = self.write_groups(lambda p: f"{p.parent.name}-{int(p.stem) % 2}")
        with self.assertRaisesRegex(DatasetError, "at least 3 independent groups"):
            self.prepare(group_csv=groups)

    def test_modifying_image_is_detected(self):
        self.prepare()
        Image.new("RGB", (8, 8), (255, 255, 255)).save(self.data / "healthy" / "00.png")
        with self.assertRaisesRegex(DatasetError, "content changed"):
            verify_manifest(self.output / "manifest.csv")

    def test_group_leakage_in_modified_manifest_is_detected(self):
        groups = self.write_groups(lambda p: f"{p.parent.name}-{int(p.stem) // 2}")
        self.prepare(group_csv=groups)
        rows = load_manifest(self.output / "manifest.csv")
        rows[0]["split"] = "test" if rows[0]["split"] == "train" else "train"
        self.rewrite_manifest(rows)
        with self.assertRaisesRegex(DatasetError, "crosses labels or splits"):
            verify_manifest(self.output / "manifest.csv")

    def test_split_changes_require_deliberate_overwrite(self):
        self.prepare(seed=1)
        with self.assertRaisesRegex(DatasetError, "existing manifest would change"):
            self.prepare(seed=99)

    def test_saved_class_mapping_is_verified(self):
        self.prepare()
        (self.output / "classes.json").write_text(json.dumps(["healthy", "disease"]), encoding="utf-8")
        with self.assertRaisesRegex(DatasetError, "classes.json"):
            verify_manifest(self.output / "manifest.csv")

    def test_cap_subsamples_whole_groups_and_records_exclusions(self):
        groups = self.write_groups(lambda p: f"{p.parent.name}-{int(p.stem) // 2}")
        summary = self.prepare(group_csv=groups, max_per_class=9)
        self.assertEqual(summary["raw_images"], 40)
        self.assertEqual(summary["unique_images_before_sampling"], 40)
        self.assertEqual(summary["unique_images"], 16)
        self.assertEqual(summary["images_excluded_by_cap"], 24)
        rows = load_manifest(self.output / "manifest.csv")
        from collections import Counter
        self.assertEqual(set(Counter(r["group_id"] for r in rows).values()), {2})
        self.assertTrue(verify_manifest(self.output / "manifest.csv")["verified"])

    def test_changed_manifest_fingerprint_is_detected(self):
        self.prepare()
        rows = load_manifest(self.output / "manifest.csv")
        # Singleton groups do not themselves detect this reassignment; the
        # persisted fingerprint still prevents silent test-set changes.
        rows[0]["split"] = "test" if rows[0]["split"] == "train" else "train"
        self.rewrite_manifest(rows)
        with self.assertRaisesRegex(DatasetError, "fingerprint differs"):
            verify_manifest(self.output / "manifest.csv")

    def test_rebase_preserves_splits_and_hashes_after_original_images_move(self):
        summary = self.prepare()
        original = load_manifest(self.output / "manifest.csv")
        moved = self.root / "relocated images"
        self.data.rename(moved)
        new_manifest = self.root / "portable" / "manifest.csv"
        rebased = rebase_manifest(self.output / "manifest.csv", moved, new_manifest)
        self.assertEqual(summary["manifest_fingerprint"], rebased["manifest_fingerprint"])
        self.assertTrue(verify_manifest(new_manifest)["verified"])
        relocated = load_manifest(new_manifest)
        self.assertEqual(
            [(r["relative_path"], r["split"], r["sha256"]) for r in original],
            [(r["relative_path"], r["split"], r["sha256"]) for r in relocated],
        )
        self.assertTrue(all(Path(r["path"]).is_relative_to(moved) for r in relocated))

    def test_rebase_rejects_altered_data_before_creating_output(self):
        self.prepare()
        Image.new("RGB", (8, 8), (255, 255, 255)).save(self.data / "healthy" / "00.png")
        new_manifest = self.root / "portable" / "manifest.csv"
        with self.assertRaisesRegex(DatasetError, "content changed"):
            rebase_manifest(self.output / "manifest.csv", self.data, new_manifest)
        self.assertFalse(new_manifest.parent.exists())

    def test_rebase_rejects_relative_path_traversal(self):
        self.prepare()
        rows = load_manifest(self.output / "manifest.csv")
        rows[0]["relative_path"] = "../outside.png"
        self.rewrite_manifest(rows)
        with self.assertRaisesRegex(DatasetError, "Unsafe relative"):
            rebase_manifest(self.output / "manifest.csv", self.data, self.root / "portable" / "manifest.csv")


if __name__ == "__main__":
    unittest.main()

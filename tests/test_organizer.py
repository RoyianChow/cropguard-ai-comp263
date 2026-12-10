"""Synthetic archive integration tests; no Kaggle performance claims are made."""

import io
import json
import tempfile
import unittest
import uuid
import zipfile
from pathlib import Path

from PIL import Image

from leaf_project.data import load_manifest, prepare_dataset, verify_manifest
from scripts.organize_kaggle import CLASS_FILE, organize


class OrganizerIntegrationTests(unittest.TestCase):
    def test_archive_duplicate_roots_and_uuid_groups_flow_into_split(self):
        classes = json.loads(CLASS_FILE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="cropguard-organizer-") as temporary:
            root = Path(temporary)
            source = root / "fixture.zip"
            with zipfile.ZipFile(source, "w") as archive:
                for label_index, label in enumerate(classes):
                    for family_index in range(3):
                        source_uuid = uuid.UUID(int=(label_index + 1) * 10 + family_index)
                        for variant in range(2):
                            image = Image.new("RGB", (8, 8), (label_index * 10, family_index * 60 + variant * 20, 73))
                            content = io.BytesIO()
                            image.save(content, format="PNG")
                            filename = f"{source_uuid}___variant{variant}.png"
                            split = "train" if variant == 0 else "valid"
                            for duplicate_root in ("New Plant Diseases", "new plant diseases"):
                                archive.writestr(f"{duplicate_root}/{split}/{label}/{filename}", content.getvalue())
            metadata = organize(source, None, metadata_only=True)
            self.assertEqual(metadata["images"], 126)
            self.assertEqual(metadata["source_uuid_families"], 63)
            self.assertEqual(metadata["uuid_families_crossing_original_train_valid"], 63)
            self.assertEqual(metadata["duplicate_archive_entries_collapsed"], 126)

            organized = root / "organized"
            organize(source, organized)
            prepared = root / "prepared"
            summary = prepare_dataset(organized, prepared, classes=classes,
                                      group_csv=organized / "source_groups.csv", max_per_class=1200)
            self.assertEqual(summary["unique_images"], 126)
            self.assertEqual(summary["split_counts"], {"train": 42, "validation": 42, "test": 42})
            self.assertTrue(verify_manifest(prepared / "manifest.csv")["verified"])
            groups = {}
            for row in load_manifest(prepared / "manifest.csv"):
                self.assertEqual(groups.setdefault(row["group_id"], row["split"]), row["split"])
            self.assertEqual(len(groups), 63)
            self.assertEqual(organize(source, organized)["images"], 126)


if __name__ == "__main__":
    unittest.main()

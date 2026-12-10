"""CLI integration checks use synthetic fixtures, never research measurements."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from leaf_project.data import prepare_dataset


PROJECT = Path(__file__).resolve().parents[1]


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cropguard cli ")
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def invoke(self, *arguments):
        return subprocess.run(
            [sys.executable, str(PROJECT / "run.py"), *map(str, arguments)],
            cwd=PROJECT, capture_output=True, text=True, timeout=60,
        )

    def make_images(self, n_classes, per_class=6):
        root = self.root / "fixture images"
        classes = [f"class_{index:02}" for index in range(n_classes)]
        for label_index, label in enumerate(classes):
            folder = root / label
            folder.mkdir(parents=True)
            for image_index in range(per_class):
                Image.new("RGB", (8, 8), (label_index * 10, image_index * 20, 33)).save(folder / f"image_{image_index}.png")
        return root, classes

    def test_help_does_not_need_tensorflow_or_download(self):
        completed = self.invoke("--help")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for command in ("prepare", "verify", "train", "evaluate", "predict"):
            self.assertIn(command, completed.stdout)

    def test_prepare_cli_uses_supplied_classes_and_output(self):
        images, classes = self.make_images(21, per_class=3)
        class_file = self.root / "selected classes.json"
        class_file.write_text(json.dumps(classes), encoding="utf-8")
        output = self.root / "prepared dataset"
        completed = self.invoke("prepare", "--data-dir", images, "--classes", class_file, "--output", output)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        summary = json.loads(completed.stdout)
        self.assertEqual(summary["n_classes"], 21)
        self.assertEqual(summary["unique_images"], 63)
        self.assertEqual(summary["split_counts"], {"train": 21, "validation": 21, "test": 21})
        self.assertTrue((output / "manifest.csv").is_file())

    def test_cli_verifies_direct_api_preparation(self):
        images, classes = self.make_images(3)
        output = self.root / "prepared dataset"
        prepare_dataset(images, output, classes=classes, expected_classes=3)
        completed = self.invoke("verify", "--manifest", output / "manifest.csv")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        verified = json.loads(completed.stdout)
        self.assertTrue(verified["verified"])
        self.assertEqual(verified["classes"], classes)
        self.assertEqual(verified["images"], 18)

    def test_cli_returns_failure_when_prepared_image_changes(self):
        images, classes = self.make_images(3)
        output = self.root / "prepared dataset"
        prepare_dataset(images, output, classes=classes, expected_classes=3)
        Image.new("RGB", (8, 8), (255, 255, 255)).save(images / classes[0] / "image_0.png")
        completed = self.invoke("verify", "--manifest", output / "manifest.csv")
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("content changed", completed.stderr + completed.stdout)

    def test_cli_rebase_preserves_split_after_moving_images(self):
        images, classes = self.make_images(3)
        prepared = self.root / "prepared dataset"
        summary = prepare_dataset(images, prepared, classes=classes, expected_classes=3)
        moved = self.root / "relocated images"
        images.rename(moved)
        output = self.root / "portable" / "manifest.csv"
        completed = self.invoke("rebase", "--manifest", prepared / "manifest.csv",
                                "--data-dir", moved, "--output", output)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        verified = json.loads(completed.stdout)
        self.assertEqual(verified["manifest_fingerprint"], summary["manifest_fingerprint"])
        self.assertEqual(verified["images"], 18)


if __name__ == "__main__":
    unittest.main()

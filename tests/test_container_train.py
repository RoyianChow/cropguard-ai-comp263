"""Container resume guards; mocked devices do not execute or evaluate models."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.container_train import validate_runtime


def runtime(name="NVIDIA GeForce RTX 2070", capability=(7, 5), tensorflow="2.20.0", keras="3.11.2"):
    details = {"device_name": name, "compute_capability": capability}
    return SimpleNamespace(
        __version__=tensorflow,
        keras=SimpleNamespace(__version__=keras),
        config=SimpleNamespace(
            list_physical_devices=lambda kind: ["gpu"] if name else [],
            experimental=SimpleNamespace(get_device_details=lambda device: details),
        ),
    )


class ContainerRuntimeTests(unittest.TestCase):
    def test_help_exposes_fresh_output_without_importing_tensorflow(self):
        project = Path(__file__).resolve().parents[1]
        completed = subprocess.run([sys.executable, str(project / "scripts/container_train.py"), "--help"],
                                   capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--output", completed.stdout)

    def test_wrong_versions_and_missing_gpu_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary)
            for tf in (runtime(tensorflow="2.21.0"), runtime(keras="3.12.0")):
                with self.assertRaisesRegex(RuntimeError, "TensorFlow 2.20.0 and Keras 3.11.2"):
                    validate_runtime(tf, destination)
            with self.assertRaisesRegex(RuntimeError, "GPU pipeline requires"):
                validate_runtime(runtime(name=""), destination)

    def test_changed_gpu_requires_fresh_output_and_preserves_existing_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary)
            record = destination / "environment.json"
            original = json.dumps({"gpu_details": [{"device_name": "NVIDIA GeForce RTX 2070",
                                                    "compute_capability": [7, 5]}]})
            record.write_text(original, encoding="utf-8")
            validate_runtime(runtime(), destination)  # JSON lists match runtime tuples.
            with self.assertRaisesRegex(RuntimeError, "fresh --output"):
                validate_runtime(runtime(name="Tesla T4"), destination)
            self.assertEqual(record.read_text(encoding="utf-8"), original)
            validate_runtime(runtime(name="Tesla T4"), destination / "fresh")


if __name__ == "__main__":
    unittest.main()

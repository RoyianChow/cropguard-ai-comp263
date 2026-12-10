"""Offline Colab upload/preparation checks with disposable synthetic images.

No download, GPU training, or experiment evaluation runs in these checks.
"""
import csv
import io
import json
import subprocess
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]


class ColabNotebookTests(unittest.TestCase):
    def setUp(self):
        self.notebook = json.loads((PROJECT / "CropGuard_AI_Colab.ipynb").read_text(encoding="utf-8"))
        self.code = ["".join(cell["source"]) for cell in self.notebook["cells"] if cell["cell_type"] == "code"]

    def test_code_cells_compile_and_contain_no_claimed_execution(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        for index, cell in enumerate(self.notebook["cells"]):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"colab-cell-{index}", "exec")
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])

    def test_source_only_zip_upload_and_preparation_without_supplied_data(self):
        content = io.BytesIO()
        with zipfile.ZipFile(content, "w") as archive:
            paths = [PROJECT / "run.py", PROJECT / "requirements.txt"]
            for folder, pattern in (("leaf_project", "*.py"), ("scripts", "*.py"), ("configs", "*.json")):
                paths.extend((PROJECT / folder).glob(pattern))
            for path in paths:
                archive.write(path, "cropguard-source/" + path.relative_to(PROJECT).as_posix())
        google = types.ModuleType("google")
        colab = types.ModuleType("google.colab")
        colab.files = types.SimpleNamespace(upload=lambda: {"source.zip": content.getvalue()})
        google.colab = colab
        with tempfile.TemporaryDirectory(prefix="cropguard-notebook-") as temporary:
            # Only substitute Colab's filesystem root; run the notebook's actual
            # safe extraction, project discovery and prepare/verify command code.
            content_root = Path(temporary).as_posix()
            upload_code = self.code[0].replace('"/content', '"' + content_root)
            scope = {"__name__": "__main__"}
            with patch.dict("sys.modules", {"google": google, "google.colab": colab}), patch("builtins.print"):
                exec(compile(upload_code, "colab-upload", "exec"), scope)
            self.assertFalse((scope["PROJECT"] / "data/prepared").exists())
            classes = json.loads((scope["PROJECT"] / "configs/classes.json").read_text())
            organized = scope["ORGANIZED"]
            groups = []
            for index, label in enumerate(classes):
                folder = organized / label
                folder.mkdir(parents=True)
                for number in range(3):
                    filename = f"fixture_{number}.png"
                    Image.new("RGB", (8, 8), (index * 10, number * 60, 35)).save(folder / filename)
                    groups.append({"path": f"{label}/{filename}", "group_id": f"fixture:{index}:{number}"})
            with (organized / "source_groups.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=("path", "group_id"))
                writer.writeheader()
                writer.writerows(groups)
            original_run = subprocess.run

            def quiet_run(*args, **kwargs):
                return original_run(*args, **kwargs, capture_output=True, text=True)

            preparation_code = next(code for code in self.code if '"run.py", "prepare"' in code)
            with patch("subprocess.run", side_effect=quiet_run), patch("builtins.print"):
                exec(compile(preparation_code, "colab-prepare", "exec"), scope)
            self.assertEqual(scope["prepared_summary"]["unique_images"], 63)
            self.assertEqual(scope["prepared_summary"]["split_counts"], {"train": 21, "validation": 21, "test": 21})
            self.assertFalse((scope["RESULTS"] / "test_summary.json").exists())


if __name__ == "__main__":
    unittest.main()

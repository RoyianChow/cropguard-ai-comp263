"""Synthetic report integration fixtures; never written into actual results.

Run with bundled Python, which includes ReportLab and pypdf:
    python -m unittest tests.test_build_report -v
"""
import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from pypdf import PdfReader

from leaf_project.data import prepare_dataset
from scripts.build_report import load_evidence, make_content, write_pdf, write_tex, add_measured_figure, compile_ieee, audit_source_key, PROJECT


class ReportIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cropguard-report-synthetic-")
        self.root = Path(self.temp.name)
        self.prepared = self.root / "prepared"
        self.results = self.root / "results"
        self.results.mkdir()
        project = Path(__file__).resolve().parents[1]
        self.classes = json.loads((project / "configs/classes.json").read_text())
        # Exercise the actual preparation schema instead of duplicating its keys.
        for i, label in enumerate(self.classes):
            folder = self.root / "source" / label
            folder.mkdir(parents=True)
            for j in range(3):
                Image.new("RGB", (8, 8), (i * 10, j * 70, 93)).save(folder / f"image{j}.png")
        self.data = prepare_dataset(self.root / "source", self.prepared, classes=self.classes)
        self.assertEqual(self.data["split_counts"], {"train": 21, "validation": 21, "test": 21})
        self.names = ["cnn_baseline", "encoder_pretrained", "encoder_random", "mobilenet_imagenet", "mobilenet_scratch"]
        metrics = {"accuracy": 1.0, "macro_precision": 1.0, "macro_recall": 1.0,
                   "macro_f1": 1.0, "cross_entropy": 0.0, "train_seconds": 1.0,
                   "total_training_seconds": 2.0, "epochs_run": 1,
                   "confusion_matrix": [[int(i == j) for j in range(21)] for i in range(21)]}
        self.train = {"fingerprint": "synthetic-run", "finalists": self.names, "experiments": []}
        self.test = {"fingerprint": "synthetic-run", "finalists": self.names, "test_images": 21,
                     "models": [{"model": name, **metrics} for name in self.names]}
        self.provenance = {"fingerprint": "synthetic-run", "manifest_fingerprint": self.data["manifest_fingerprint"],
                           "config": json.loads((project / "configs/experiments.json").read_text())}
        self.write("training_summary.json", self.train)
        self.write("test_summary.json", self.test)
        self.write("provenance.json", self.provenance)
        cnn_folder = self.results / "cnn_baseline"
        cnn_folder.mkdir()
        (cnn_folder / "history.json").write_text(json.dumps({"loss": [1.0, 0.0], "val_loss": [1.0, 0.0],
                                                            "accuracy": [0.0, 1.0], "val_accuracy": [0.0, 1.0]}))
        (cnn_folder / "training.json").write_text(json.dumps({"fingerprint": "synthetic-run", "epochs_run": 2, "best_epoch": 2}))
        with (self.results / "validation_comparison.csv").open("w", newline="", encoding="utf-8") as target:
            fields = ["model", "accuracy", "macro_precision", "macro_recall", "macro_f1", "cross_entropy", "train_seconds", "total_training_seconds"]
            writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for variant in self.provenance["config"]["cnn_variants"]:
                writer.writerow({"model": "cnn_" + variant["name"], **metrics})

    def tearDown(self):
        self.temp.cleanup()

    def write(self, name, value):
        (self.results / name).write_text(json.dumps(value), encoding="utf-8")

    def test_actual_preparation_schema_and_five_model_measured_report(self):
        evidence = load_evidence(self.prepared, self.results, "measured")
        self.assertTrue(evidence["completed"])
        self.assertFalse(evidence["draft"])
        content = make_content(evidence)
        content["title"] = "SYNTHETIC TEST FIXTURE - " + content["title"]
        text = json.dumps(content)
        self.assertIn("21 training, 21 validation and 21 test", text)
        self.assertIn("historical ImageNet pretraining", text)
        self.assertIn("Provisional contribution draft", text)
        self.assertIn("not verified claims of completed human work", text)
        result_section = next(s for s in content["sections"] if s["title"].startswith("IV."))
        self.assertEqual(len(result_section["tables"][0]["rows"]), 5)
        self.assertEqual(len(result_section["tables"][1]["rows"]), 6)
        preview = self.root / "synthetic_preview.pdf"
        pages = write_pdf(content, preview)
        self.assertLessEqual(pages, 4)
        self.assertEqual(pages, len(PdfReader(preview).pages))
        source = self.root / "synthetic_report.tex"
        write_tex(content, source)
        self.assertIn(r"\documentclass[conference]{IEEEtran}", source.read_text())
        self.assertLess(source.read_text().index(r"\FloatBarrier"), source.read_text().index(r"\begin{thebibliography}"))

    def test_evidence_paths_are_portable_inside_project(self):
        self.assertEqual(audit_source_key(PROJECT / "data/prepared/dataset_summary.json"), "data/prepared/dataset_summary.json")
        self.assertEqual(audit_source_key(self.root / "external.json"), str((self.root / "external.json").resolve()))

    def test_fingerprint_mismatches_rejected(self):
        with self.subTest("training/test"):
            self.test["fingerprint"] = "different-run"
            self.write("test_summary.json", self.test)
            with self.assertRaisesRegex(ValueError, "Training and test"):
                load_evidence(self.prepared, self.results, "measured")
        self.test["fingerprint"] = "synthetic-run"
        self.write("test_summary.json", self.test)
        with self.subTest("prepared/provenance"):
            self.provenance["manifest_fingerprint"] = "different-manifest"
            self.write("provenance.json", self.provenance)
            with self.assertRaisesRegex(ValueError, "Prepared dataset"):
                load_evidence(self.prepared, self.results, "measured")

    def test_test_count_mismatch_rejected(self):
        self.test["test_images"] = 999
        self.write("test_summary.json", self.test)
        with self.assertRaisesRegex(ValueError, "Test evaluation count"):
            load_evidence(self.prepared, self.results, "measured")

    def test_missing_final_results_cannot_be_marked_measured(self):
        (self.results / "test_summary.json").unlink()
        with self.assertRaisesRegex(ValueError, "all five"):
            load_evidence(self.prepared, self.results, "measured")
        evidence = load_evidence(self.prepared, self.results, "auto")
        self.assertTrue(evidence["draft"])
        content = make_content(evidence)
        self.assertIn("DRAFT", content["status"])

    def test_incomplete_finalist_list_cannot_be_marked_measured(self):
        self.test["models"].pop()
        self.write("test_summary.json", self.test)
        with self.assertRaisesRegex(ValueError, "all five"):
            load_evidence(self.prepared, self.results, "measured")

    def test_short_budget_and_reconstruction_measurements_are_reported(self):
        self.train["experiments"] = [
            {"name": "mobilenet_scratch", "epochs_run": 4, "max_epochs": 8, "best_epoch": 1},
            {"name": "autoencoder", "validation": {"mse": 0.01234}},
        ]
        self.write("training_summary.json", self.train)
        content = make_content(load_evidence(self.prepared, self.results, "measured"))
        text = json.dumps(content)
        self.assertIn("ran 4 of at most 8 epochs and selected epoch 1", text)
        self.assertIn("MSE 0.01234", text)
        self.assertIn("does not establish general inferiority", text)

    @unittest.skipUnless(os.environ.get("REPORT_PLOT_PYTHON"), "Set REPORT_PLOT_PYTHON to enable real plot integration")
    def test_measured_figure_and_optional_ieeetran_compilation(self):
        evidence = load_evidence(self.prepared, self.results, "measured")
        content = make_content(evidence)
        content["title"] = "SYNTHETIC TEST FIXTURE - " + content["title"]
        output = self.root / "report"
        output.mkdir()
        figure = add_measured_figure(content, evidence, self.results, output, Path(os.environ["REPORT_PLOT_PYTHON"]))
        self.assertEqual(figure["best_epoch"], 2)
        self.assertEqual(figure["epochs"], 2)
        self.assertTrue((output / figure["raster"]).is_file())
        self.assertTrue((output / figure["vector"]).is_file())
        self.assertLessEqual(write_pdf(content, output / "synthetic_preview.pdf"), 4)
        source = output / "synthetic_report.tex"
        write_tex(content, source)
        self.assertIn("figures/cnn_learning_curves.pdf", source.read_text())
        if os.environ.get("REPORT_TECTONIC"):
            self.assertLessEqual(compile_ieee(source, Path(os.environ["REPORT_TECTONIC"])), 4)


if __name__ == "__main__":
    unittest.main()

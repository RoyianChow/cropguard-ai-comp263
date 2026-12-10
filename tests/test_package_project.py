"""Portable hand-in validation; fixtures never enter measured results."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.package_project import validate_evidence


class PackageEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "renamed_project"
        self.results = self.root / "results/full"
        self.report = self.root / "docs/report"
        self.results.mkdir(parents=True)
        self.report.mkdir(parents=True)
        self.pdf = self.report / "analysis_report.pdf"
        self.pdf.write_bytes(b"Reviewed PDF fixture")
        self.checkpoint = self.results / "fixture/best.keras"
        self.checkpoint.parent.mkdir()
        self.checkpoint.write_bytes(b"Checkpoint fixture")
        self.summary = self.results / "test_summary.json"
        self.summary.write_text(json.dumps({"fingerprint": "fixture", "models": [{}]*5}))
        (self.results / "training_summary.json").write_text(json.dumps({
            "fingerprint": "fixture", "experiments": [{"name": "fixture",
            "checkpoint": "fixture/best.keras", "model_sha256": self.digest(self.checkpoint)}]}))
        self.audit = {"measured_complete": True, "official_ieeetran_compiled": True,
            "official_pdf_pages": 3, "visual_review_completed": True,
            "reviewed_pdf_sha256": self.digest(self.pdf),
            "source_sha256": {"results/full/test_summary.json": self.digest(self.summary)}}
        self.save_audit()

    @staticmethod
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def save_audit(self):
        (self.report / "report_build.json").write_text(json.dumps(self.audit))

    def test_relative_and_legacy_audits_work_after_relocation(self):
        validate_evidence(self.root)
        self.audit["source_sha256"] = {
            r"C:\old\computer\comp263_leaf_project\results\full\test_summary.json": self.digest(self.summary)}
        self.save_audit()
        validate_evidence(self.root)

    def test_changed_reviewed_pdf_rejected(self):
        self.pdf.write_bytes(b"Different unreviewed PDF")
        with self.assertRaisesRegex(RuntimeError, "Render and review"):
            validate_evidence(self.root)

    def test_missing_checkpoint_rejected(self):
        self.checkpoint.unlink()
        with self.assertRaisesRegex(RuntimeError, "Missing or unsafe"):
            validate_evidence(self.root)

    def test_changed_checkpoint_rejected(self):
        self.checkpoint.write_bytes(b"Different model")
        with self.assertRaisesRegex(RuntimeError, "Checkpoint changed"):
            validate_evidence(self.root)

    def test_changed_report_source_rejected(self):
        self.summary.write_text(json.dumps({"fingerprint": "different", "models": [{}]*5}))
        with self.assertRaisesRegex(RuntimeError, "evidence changed"):
            validate_evidence(self.root)


if __name__ == "__main__":
    unittest.main()

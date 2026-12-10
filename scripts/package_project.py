"""Package completed evidence, source and report; exclude datasets and caches."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def validate_evidence(root):
    """Validate the current portable bundle, including the reviewed PDF and models."""
    root = Path(root).resolve()
    summary = root / "results/full/test_summary.json"
    report = root / "docs/report/analysis_report.pdf"
    if not summary.is_file() or not report.is_file():
        raise RuntimeError("Complete test evaluation and the analysis report before packaging")
    measured = json.loads(summary.read_text())
    if len(measured.get("models", [])) != 5:
        raise RuntimeError("Expected five evaluated finalists")
    audit_path = report.with_name("report_build.json")
    audit = json.loads(audit_path.read_text())
    if not audit.get("measured_complete") or not audit.get("official_ieeetran_compiled"):
        raise RuntimeError("Package only the compiled IEEEtran report built from completed measurements")
    if not 1 <= audit.get("official_pdf_pages", 0) <= 4:
        raise RuntimeError("Official report must fit the four-page limit")
    if not audit.get("visual_review_completed") or hashlib.sha256(report.read_bytes()).hexdigest() != audit.get("reviewed_pdf_sha256"):
        raise RuntimeError("Render and review the current official PDF before packaging")
    sources = audit.get("source_sha256", {})
    if not sources:
        raise RuntimeError("Report evidence audit is empty")
    for source, expected in sources.items():
        # Current audits use project-relative paths. Support historical Windows
        # audits after extraction on another machine without consulting old files.
        normalized = source.replace("\\", "/")
        marker = "/comp263_leaf_project/"
        if marker in normalized:
            normalized = normalized.split(marker, 1)[1]
        candidate = (root / normalized).resolve()
        if not candidate.is_relative_to(root):
            raise RuntimeError(f"Report evidence must be inside the project: {source}")
        if hashlib.sha256(candidate.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Report evidence changed after compilation: {source}")
    training = json.loads((root / "results/full/training_summary.json").read_text())
    if training["fingerprint"] != measured["fingerprint"]:
        raise RuntimeError("Training and test evidence belong to different runs")
    for record in training["experiments"]:
        checkpoint = (root / "results/full" / record["checkpoint"]).resolve()
        if not checkpoint.is_relative_to(root / "results/full") or not checkpoint.is_file():
            raise RuntimeError(f"Missing or unsafe trained checkpoint: {record['name']}")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != record["model_sha256"]:
            raise RuntimeError(f"Checkpoint changed: {record['name']}")
    return measured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    validate_evidence(ROOT)
    selected = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if any(part in {"__pycache__", ".venv", ".git", "node_modules"} for part in relative.parts):
            continue
        if relative.parts[0] == "data" and relative.parts[:2] != ("data", "prepared"):
            continue
        if path.suffix in {".pyc", ".zip", ".aux", ".log", ".out", ".tmp"}:
            continue
        if "_preview" in path.name or relative.parts[:2] == ("docs", "rendered"):
            continue
        if path.name == "package_inventory.json" or path.name == ".env" or path.name.startswith(".env."):
            continue
        selected.append((path, relative))
    inventory = [{"path": str(relative.as_posix()), "bytes": path.stat().st_size,
                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                 for path, relative in selected]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path, relative in selected:
            archive.write(path, str(Path(ROOT.name) / relative))
        archive.writestr(f"{ROOT.name}/package_inventory.json", json.dumps(inventory, indent=2))
    with zipfile.ZipFile(args.output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP integrity check failed: {bad}")
    print(json.dumps({"archive": str(args.output.resolve()), "files": len(selected) + 1,
                      "bytes": args.output.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()

"""Command-line entry point; run from the project folder. See README.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="CropGuard AI experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download", help="Download the agreed public Kaggle dataset")
    download.add_argument("--handle", default="vipoooool/new-plant-diseases-dataset")
    prep = sub.add_parser("prepare", help="Deduplicate and split an organized image directory")
    prep.add_argument("--data-dir", type=Path, required=True)
    prep.add_argument("--output", type=Path, default=Path("data/prepared"))
    prep.add_argument("--classes", type=Path, default=Path("configs/classes.json"))
    prep.add_argument("--groups", type=Path)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--max-per-class", type=int, default=1200,
                      help="Whole-group cap; 1200 x 21 targets about 25,200 images")
    verify = sub.add_parser("verify", help="Verify a saved dataset manifest")
    verify.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.csv"))
    rebase = sub.add_parser("rebase", help="Relocate an existing split without changing membership")
    rebase.add_argument("--manifest", type=Path, required=True)
    rebase.add_argument("--data-dir", type=Path, required=True)
    rebase.add_argument("--output", type=Path, required=True)
    for command in ("train", "evaluate"):
        cmd = sub.add_parser(command)
        cmd.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.csv"))
        cmd.add_argument("--classes", type=Path, default=Path("data/prepared/classes.json"))
        cmd.add_argument("--config", type=Path, default=Path("configs/experiments.json"))
        cmd.add_argument("--output", type=Path, default=Path("results/full"))
    pred = sub.add_parser("predict", help="Classify one image with a saved classifier")
    pred.add_argument("--model", type=Path, required=True)
    pred.add_argument("--image", type=Path, required=True)
    pred.add_argument("--classes", type=Path, default=Path("data/prepared/classes.json"))
    args = parser.parse_args()
    if args.command == "download":
        import kagglehub
        print(kagglehub.dataset_download(args.handle))
    elif args.command == "prepare":
        from leaf_project.data import prepare_dataset
        classes = json.loads(args.classes.read_text(encoding="utf-8"))
        summary = prepare_dataset(args.data_dir, args.output, classes=classes,
                                  seed=args.seed, group_csv=args.groups,
                                  max_per_class=args.max_per_class)
        print(json.dumps(summary, indent=2))
    elif args.command == "verify":
        from leaf_project.data import verify_manifest
        print(json.dumps(verify_manifest(args.manifest), indent=2))
    elif args.command == "rebase":
        from leaf_project.data import rebase_manifest
        print(json.dumps(rebase_manifest(args.manifest, args.data_dir, args.output), indent=2))
    elif args.command in ("train", "evaluate"):
        from leaf_project.training import ExperimentRunner
        config = json.loads(args.config.read_text(encoding="utf-8"))
        runner = ExperimentRunner(args.manifest, args.classes, args.output, config)
        result = runner.run() if args.command == "train" else runner.evaluate()
        print(json.dumps(result, indent=2, default=str))
    else:
        from leaf_project.inference import predict_image
        print(json.dumps(predict_image(args.model, args.image, args.classes), indent=2))


if __name__ == "__main__":
    main()


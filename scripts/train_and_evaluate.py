"""Run the prepared study and record actual environment dependencies."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--results", type=Path, default=ROOT / "results/full")
    args = parser.parse_args()
    import tensorflow as tf
    if args.require_gpu and not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("GPU required for this run, but TensorFlow did not register one")
    from leaf_project.training import ExperimentRunner
    config = json.loads((ROOT / "configs/experiments.json").read_text())
    runner = ExperimentRunner(args.prepared / "manifest.csv", args.prepared / "classes.json", args.results, config)
    runner.run()
    runner.evaluate()
    with (args.results / "environment-lock.txt").open("w") as handle:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=handle, check=True)
    print("Completed all requested training and held-out evaluation.", flush=True)


if __name__ == "__main__":
    main()

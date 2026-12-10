"""Run the agreed study inside the official TensorFlow GPU container.

The project is mounted at /work and organized images at /dataset. Results are
written to the project bind mount. Existing completed fits are safely reused.
"""
from pathlib import Path
import subprocess
import sys
import csv
import shutil
import argparse
import os
import sysconfig
import json


def validate_runtime(tf, output: Path) -> None:
    """Reject unexpected versions or a resume on different GPU hardware."""
    if tf.__version__ != "2.20.0" or tf.keras.__version__ != "3.11.2":
        raise RuntimeError("This study requires TensorFlow 2.20.0 and Keras 3.11.2")
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("GPU pipeline requires a TensorFlow-registered GPU; refusing silent CPU fallback")
    saved_environment = output / "environment.json"
    if saved_environment.is_file():
        previous = json.loads(saved_environment.read_text(encoding="utf-8"))
        current = [tf.config.experimental.get_device_details(device) for device in gpus]

        def identity(details):
            return sorted((item.get("device_name", ""), tuple(item.get("compute_capability", ())))
                          for item in details)

        if identity(previous.get("gpu_details", [])) != identity(current):
            raise RuntimeError("GPU hardware differs from the saved training environment. "
                               "Choose a fresh --output directory, such as results/docker_reproduction.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/full"),
                        help="Results directory; relative paths are resolved from the project root")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output if args.output.is_absolute() else root / args.output
    if os.environ.get("CROPGUARD_GPU_BOOTSTRAPPED") != "1":
        subprocess.run([sys.executable, "-m", "pip", "install", "matplotlib>=3.8,<4", "Pillow>=10,<14",
                        "keras==3.11.2", "nvidia-cudnn-cu12==9.3.0.75",
                        "nvidia-cublas-cu12==12.5.3.2"], check=True)
        # TF2.20's GPU image can contain cuDNN8 although its wheel requires9.
        # The dynamic loader reads this path when a new process starts.
        packages = Path(sysconfig.get_paths()["purelib"])
        environment = dict(os.environ)
        environment["LD_LIBRARY_PATH"] = ":".join([
            str(packages / "nvidia/cudnn/lib"), str(packages / "nvidia/cublas/lib"),
            environment.get("LD_LIBRARY_PATH", ""),
        ])
        environment["CROPGUARD_GPU_BOOTSTRAPPED"] = "1"
        environment["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
        os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], environment)
    import tensorflow as tf
    validate_runtime(tf, output)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from leaf_project.data import rebase_manifest
    from leaf_project.training import ExperimentRunner
    if args.archive:
        from organize_kaggle import organize
        from leaf_project.data import prepare_dataset
        local_data = Path("/tmp/cropguard_leaf21")
        organize(args.archive, local_data)
        classes = json.loads((root / "configs/classes.json").read_text())
        prepared = root / "data/prepared"
        if (prepared / "manifest.csv").exists():
            # A supplied split may contain Windows or another container's
            # absolute paths. Preserve membership while validating local images.
            rebase_manifest(prepared / "manifest.csv", local_data,
                            prepared / "manifest.csv")
        else:
            prepare_dataset(local_data, prepared, classes=classes,
                            group_csv=local_data / "source_groups.csv", max_per_class=1200)
        for name in ("source_groups.csv", "source_audit.csv", "organization_summary.json"):
            shutil.copyfile(local_data / name, prepared / name)
        config = json.loads((root / "configs/experiments.json").read_text())
        runner = ExperimentRunner(prepared / "manifest.csv", prepared / "classes.json",
                                  output, config)
        runner.run()
        runner.evaluate()
        with (output / "environment-lock.txt").open("w") as handle:
            subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=handle, check=True)
        print("All enabled experiments and final evaluation completed.", flush=True)
        return
    # Windows bind mounts are expensive for repeated small-image reads. Copy only
    # the fixed selected images into the container's local filesystem once.
    local_data = Path("/tmp/cropguard_selected")
    with (root / "data/prepared/manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for index, row in enumerate(rows, 1):
        relative = Path(row["relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe relative image path in manifest")
        destination = local_data / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path("/dataset") / relative, destination)
        if index % 5000 == 0:
            print(f"Copied {index}/{len(rows)} selected images to container storage", flush=True)
    rebase_manifest(root / "data/prepared/manifest.csv", local_data,
                    root / "data/prepared_gpu/manifest.csv")
    config = json.loads((root / "configs/experiments.json").read_text())
    runner = ExperimentRunner(root / "data/prepared_gpu/manifest.csv",
                              root / "data/prepared_gpu/classes.json",
                              output, config)
    runner.run()
    runner.evaluate()
    with (output / "environment-lock.txt").open("w") as handle:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=handle, check=True)
    print("All enabled experiments and final evaluation completed.", flush=True)


if __name__ == "__main__":
    main()

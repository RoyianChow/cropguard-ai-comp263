"""Training, validation-only selection, and a separate final test evaluation.

`run()` never builds a test dataset. `evaluate()` freezes the validation-selected
finalist list before opening the test images. Existing completed training runs
are reused only when their dataset, source, configuration and model hash match.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf

from .models import (DEFAULT_CNN_VARIANTS, build_autoencoder, build_cnn,
                     build_encoder_classifier, build_mobilenet, make_optimizer)


DEFAULT_CONFIG = {
    "image_size": 128, "batch_size": 32, "seed": 42,
    "epochs": 20, "autoencoder_epochs": 20, "patience": 4,
    "learning_rate": 0.001, "sgd_learning_rate": 0.001,
    "augment": True, "experiments": ["cnn", "autoencoder", "mobilenet"],
    "cnn_variants": DEFAULT_CNN_VARIANTS, "encoder_filters": [32, 64, 128],
    "head_dropout": 0.4, "mobile_alpha": 1.0, "verbose": 2,
    "data_parallel_calls": 2, "prefetch_batches": 2,
    "deterministic": True,
}


def _save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def classification_metrics(labels, probabilities, class_names: list[str]) -> dict:
    """Macro metrics include every selected class; undefined ratios become zero."""
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    n_classes = len(class_names)
    if y.size == 0 or p.shape != (y.size, n_classes):
        raise ValueError("Predictions must be an N x number_of_classes array")
    if not np.isfinite(p).all() or np.any(y < 0) or np.any(y >= n_classes):
        raise ValueError("Invalid labels or non-finite probabilities")
    predictions = p.argmax(axis=1)
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (y, predictions), 1)
    true_positives = np.diag(matrix)
    support = matrix.sum(axis=1)
    predicted_support = matrix.sum(axis=0)
    precision = np.divide(true_positives, predicted_support,
                          out=np.zeros(n_classes, dtype=float), where=predicted_support != 0)
    recall = np.divide(true_positives, support,
                       out=np.zeros(n_classes, dtype=float), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(n_classes, dtype=float), where=(precision + recall) != 0)
    return {
        "n_images": int(y.size), "accuracy": float(np.mean(predictions == y)),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "cross_entropy": float(-np.log(np.clip(p[np.arange(y.size), y], 1e-7, 1)).mean()),
        "confusion_matrix": matrix.tolist(),
        "per_class": [{"class": name, "precision": float(precision[i]),
                       "recall": float(recall[i]), "f1": float(f1[i]),
                       "support": int(support[i])} for i, name in enumerate(class_names)],
    }


class ExperimentRunner:
    """Run a reproducible, auditable set of neural-network comparisons.

    Configuration is stored under output_dir and cannot be silently changed on
    resume. Use a new output directory for a new experiment design. Interrupted
    model fits restart from their seed rather than pretending to continue an
    exact optimizer/data-shuffle state. Completed fits are reused.
    """

    def __init__(self, manifest_path, classes_path, output_dir, config: dict | None = None):
        self.manifest_path = Path(manifest_path).resolve()
        self.classes_path = Path(classes_path).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.config = copy.deepcopy(DEFAULT_CONFIG)
        self.config.update(copy.deepcopy(config or {}))
        unknown = set(self.config) - set(DEFAULT_CONFIG)
        if unknown:
            raise ValueError(f"Unknown training configuration keys: {sorted(unknown)}")
        self._validate_config()
        # Configure allocation before creating any model or dataset. This lets
        # the desktop and other processes retain their existing GPU allocations.
        # It limits initial reservation, not the peak memory a model may need.
        for gpu in tf.config.list_physical_devices("GPU"):
            if not tf.config.experimental.get_memory_growth(gpu):
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except RuntimeError as exc:
                    raise RuntimeError(
                        "TensorFlow initialized this GPU before memory growth was enabled. "
                        "Restart Python with TF_FORCE_GPU_ALLOW_GROWTH=true."
                    ) from exc
        self.classes = _read_json(self.classes_path)
        if not isinstance(self.classes, list) or len(self.classes) < 2 or len(set(self.classes)) != len(self.classes):
            raise ValueError("classes.json must be a unique list of at least two class names")
        with self.manifest_path.open(newline="", encoding="utf-8-sig") as source:
            self.rows = list(csv.DictReader(source))
        self._validate_rows()
        self.splits = {split: [row for row in self.rows if row["split"] == split]
                       for split in ("train", "val", "test")}
        from .data import verify_manifest
        verified = verify_manifest(self.manifest_path)
        self.manifest_fingerprint = verified["manifest_fingerprint"]
        self.output_dir.mkdir(parents=True, exist_ok=True)
        source_hash = hashlib.sha256(
            Path(__file__).read_bytes() + Path(__file__).with_name("models.py").read_bytes()
        ).hexdigest()
        provenance = {"manifest_fingerprint": self.manifest_fingerprint,
                      "classes_sha256": hashlib.sha256(json.dumps(self.classes, ensure_ascii=True).encode()).hexdigest(),
                      "source_sha256": source_hash, "config": self.config,
                      "tensorflow": tf.__version__}
        self.fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
        provenance["fingerprint"] = self.fingerprint
        existing = self.output_dir / "provenance.json"
        if existing.exists() and _read_json(existing)["fingerprint"] != self.fingerprint:
            raise ValueError("This output directory belongs to a different dataset/configuration/code. "
                             "Use a new results directory; existing experiment evidence was preserved.")
        _save_json(existing, provenance)
        environment = {
            "python": platform.python_version(), "platform": platform.platform(),
            "tensorflow": tf.__version__, "numpy": np.__version__,
            "keras": getattr(tf.keras, "__version__", "bundled with TensorFlow"),
            "devices": [{"name": d.name, "type": d.device_type}
                        for d in tf.config.list_physical_devices()],
            "gpu_details": [tf.config.experimental.get_device_details(d)
                            for d in tf.config.list_physical_devices("GPU")],
            "gpu_memory_growth": {d.name: tf.config.experimental.get_memory_growth(d)
                                  for d in tf.config.list_physical_devices("GPU")},
        }
        # Preserve the training host record when a teammate evaluates a copy.
        if not (self.output_dir / "environment.json").exists():
            _save_json(self.output_dir / "environment.json", environment)
        self.environment = environment
        if self.config["deterministic"]:
            tf.config.experimental.enable_op_determinism()

    def _validate_config(self):
        c = self.config
        for key in ("image_size", "batch_size", "epochs", "autoencoder_epochs", "data_parallel_calls", "prefetch_batches"):
            if not isinstance(c[key], int) or c[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if c["patience"] < 0 or not 0 <= c["head_dropout"] < 1:
            raise ValueError("Invalid patience or head_dropout")
        if not c["experiments"] or set(c["experiments"]) - {"cnn", "autoencoder", "mobilenet"}:
            raise ValueError("experiments must select cnn, autoencoder, and/or mobilenet")
        names = []
        for variant in c["cnn_variants"]:
            name = variant["name"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
                raise ValueError("CNN variant names may contain only letters, digits, _ and -")
            names.append(name)
        if "cnn" in c["experiments"] and (not names or len(names) != len(set(names))):
            raise ValueError("CNN variants need distinct names")

    def _validate_rows(self):
        required = {"path", "label", "class_index", "split", "group_id", "sha256"}
        if not self.rows or not required.issubset(self.rows[0]):
            raise ValueError(f"manifest.csv needs fields {sorted(required)} and nonempty rows")
        group_splits, hash_splits, seen_paths = {}, {}, set()
        counts = {s: set() for s in ("train", "val", "test")}
        for row in self.rows:
            split = row["split"]
            if split == "validation":
                row["split"] = split = "val"
            index = int(row["class_index"])
            if split not in counts or not 0 <= index < len(self.classes) or row["label"] != self.classes[index]:
                raise ValueError("Manifest labels/splits do not match classes.json")
            path = Path(row["path"])
            if not path.is_absolute():
                path = self.manifest_path.parent / path
            path = path.resolve()
            row["path"] = str(path)
            if not path.is_file() or str(path).casefold() in seen_paths:
                raise ValueError(f"Missing or repeated image: {path}")
            seen_paths.add(str(path).casefold())
            counts[split].add(index)
            for key, mapping in ((row["group_id"], group_splits), (row["sha256"], hash_splits)):
                if key in mapping and mapping[key] != split:
                    raise ValueError("Group or duplicate-image leakage across manifest splits")
                mapping[key] = split
        for split, indices in counts.items():
            if len(indices) != len(self.classes):
                raise ValueError(f"Every class needs at least one image in {split}")

    def _dataset(self, split: str, reconstruct: bool = False, training: bool = False):
        if training and split != "train":
            raise ValueError("Only the training split may be shuffled or augmented")
        rows = self.splits[split]
        paths = [row["path"] for row in rows]
        labels = np.asarray([int(row["class_index"]) for row in rows], dtype=np.int32)
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if training:
            ds = ds.shuffle(len(rows), seed=self.config["seed"], reshuffle_each_iteration=True)
        size = self.config["image_size"]

        def load(path, label):
            pixels = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            pixels.set_shape((None, None, 3))
            pixels = tf.image.resize(tf.cast(pixels, tf.float32), (size, size), antialias=True)
            # Ordinary online augmentation is confined to supervised training.
            # Autoencoder inputs/targets are the same unaugmented training image.
            if training and not reconstruct and self.config["augment"]:
                pixels = tf.image.random_flip_left_right(pixels, seed=self.config["seed"])
                pixels = tf.image.random_flip_up_down(pixels, seed=self.config["seed"] + 1)
            return (pixels, pixels / 255.0) if reconstruct else (pixels, label)

        options = tf.data.Options()
        options.experimental_deterministic = True
        options.threading.private_threadpool_size = self.config["data_parallel_calls"]
        ds = ds.with_options(options).map(load, num_parallel_calls=self.config["data_parallel_calls"], deterministic=True)
        return ds.batch(self.config["batch_size"]).prefetch(self.config["prefetch_batches"])

    def _seed(self):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.config["seed"])

    def _verify_data(self):
        from .data import verify_manifest
        if verify_manifest(self.manifest_path)["manifest_fingerprint"] != self.manifest_fingerprint:
            raise ValueError("Dataset changed after this runner was initialized")

    def _fit(self, name: str, factory, optimizer: str = "adam", reconstruct: bool = False,
             pretraining_seconds: float = 0.0) -> dict:
        folder = self.output_dir / name
        folder.mkdir(exist_ok=True)
        _save_json(folder / "classes.json", self.classes)
        result_path, checkpoint = folder / "training.json", folder / "best.keras"
        if result_path.exists():
            result = _read_json(result_path)
            if (result.get("fingerprint") == self.fingerprint and checkpoint.is_file()
                    and result.get("model_sha256") == _digest(checkpoint)):
                return result
            raise ValueError(f"Completed evidence changed or is incomplete: {folder}")
        self._seed()
        model = factory()
        with (folder / "model_summary.txt").open("w", encoding="utf-8") as summary:
            model.summary(print_fn=lambda line: summary.write(line + "\n"))
        model.compile(
            optimizer=make_optimizer(optimizer, self.config["learning_rate"], self.config["sgd_learning_rate"]),
            loss="mse" if reconstruct else "sparse_categorical_crossentropy",
            metrics=[] if reconstruct else ["accuracy"],
            jit_compile=False,
        )
        max_epochs = self.config["autoencoder_epochs"] if reconstruct else self.config["epochs"]
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", save_best_only=True, mode="min"),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=self.config["patience"]),
            tf.keras.callbacks.CSVLogger(str(folder / "history.csv")),
            tf.keras.callbacks.TerminateOnNaN(),
        ]
        start = time.perf_counter()
        history = model.fit(
            self._dataset("train", reconstruct=reconstruct, training=True),
            validation_data=self._dataset("val", reconstruct=reconstruct),
            epochs=max_epochs, callbacks=callbacks, verbose=self.config["verbose"], shuffle=False,
        )
        seconds = time.perf_counter() - start
        clean_history = {key: [float(v) for v in values] for key, values in history.history.items()}
        if not clean_history.get("val_loss") or not np.isfinite(clean_history["val_loss"]).all():
            raise RuntimeError(f"Non-finite or absent validation losses for {name}; no valid result recorded")
        _save_json(folder / "history.json", clean_history)
        self._plot_history(clean_history, folder / "training_curves.png")
        best = tf.keras.models.load_model(checkpoint, compile=False)
        if reconstruct:
            val_mse = self._reconstruction_metrics(best, folder)
            validation = {"mse": val_mse}
        else:
            validation = self._score(best, "val", folder, "validation")
        result = {
            "name": name, "fingerprint": self.fingerprint,
            "model_sha256": _digest(checkpoint), "checkpoint": f"{name}/best.keras",
            "seed": self.config["seed"], "epochs_run": len(clean_history["loss"]),
            "max_epochs": max_epochs, "best_epoch": int(np.argmin(clean_history["val_loss"]) + 1),
            "train_seconds": seconds, "pretraining_seconds": pretraining_seconds,
            "total_training_seconds": seconds + pretraining_seconds,
            "parameters": int(model.count_params()),
            "trainable_parameters": int(sum(np.prod(v.shape) for v in model.trainable_weights)),
            "optimizer": optimizer, "learning_rate": float(
                self.config["sgd_learning_rate"] if optimizer.lower() == "sgd" else self.config["learning_rate"]),
            "validation": validation, "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
        _save_json(result_path, result)
        del model, best
        return result

    def _score(self, model, split: str, folder: Path, prefix: str) -> dict:
        rows = self.splits[split]
        labels = [int(row["class_index"]) for row in rows]
        probabilities = model.predict(self._dataset(split), verbose=0)
        metrics = classification_metrics(labels, probabilities, self.classes)
        _save_json(folder / f"{prefix}_metrics.json", metrics)
        _csv(folder / f"{prefix}_per_class.csv", metrics["per_class"],
             ["class", "precision", "recall", "f1", "support"])
        with (folder / f"{prefix}_confusion_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["actual / predicted", *self.classes])
            for label, counts in zip(self.classes, metrics["confusion_matrix"]):
                writer.writerow([label, *counts])
        self._plot_confusion(metrics["confusion_matrix"], folder / f"{prefix}_confusion_matrix.png")
        predictions = probabilities.argmax(axis=1)
        _csv(folder / f"{prefix}_predictions.csv", [
            {"path": row["path"], "actual": row["label"],
             "predicted": self.classes[int(pred)], "confidence": float(prob[int(pred)])}
            for row, pred, prob in zip(rows, predictions, probabilities)
        ], ["path", "actual", "predicted", "confidence"])
        return metrics

    def _reconstruction_metrics(self, model, folder: Path) -> float:
        # Streaming reconstruction evaluation avoids retaining all RGB images in RAM.
        squared_error, pixels = 0.0, 0
        sample = None
        for images, targets in self._dataset("val", reconstruct=True):
            predicted = model(images, training=False).numpy()
            actual = targets.numpy()
            squared_error += float(np.square(predicted.astype(np.float64) - actual).sum())
            pixels += actual.size
            if sample is None:
                sample = (actual[:6], predicted[:6])
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        original, reconstructed = sample
        fig, axes = plt.subplots(2, len(original), figsize=(2.2 * len(original), 4.8), squeeze=False)
        for i in range(len(original)):
            axes[0, i].imshow(original[i]); axes[1, i].imshow(np.clip(reconstructed[i], 0, 1))
            axes[0, i].axis("off"); axes[1, i].axis("off")
        fig.suptitle("Validation reconstruction: original (top), autoencoder (bottom)")
        fig.tight_layout(); fig.savefig(folder / "validation_reconstructions.png", dpi=140); plt.close(fig)
        return squared_error / pixels

    def _plot_history(self, history: dict, path: Path):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        has_accuracy = "accuracy" in history
        fig, axes = plt.subplots(1, 2 if has_accuracy else 1, figsize=(10 if has_accuracy else 6, 4), squeeze=False)
        for column, metric in enumerate(["loss", "accuracy"] if has_accuracy else ["loss"]):
            ax = axes[0, column]
            epochs = range(1, len(history[metric]) + 1)
            ax.plot(epochs, history[metric], label="train")
            ax.plot(epochs, history[f"val_{metric}"], label="validation")
            ax.set(xlabel="Epoch", ylabel=metric, title=metric.capitalize()); ax.legend()
        fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)

    def _plot_confusion(self, matrix, path: Path):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        width = max(8, len(self.classes) * 0.46)
        fig, ax = plt.subplots(figsize=(width + 3, width))
        display = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(self.classes)), self.classes, rotation=90, fontsize=8)
        ax.set_yticks(range(len(self.classes)), self.classes, fontsize=8)
        ax.set(xlabel="Predicted class", ylabel="Actual class", title=path.stem.replace("_", " "))
        if len(self.classes) <= 25:
            threshold = np.asarray(matrix).max() / 2
            for i, row in enumerate(matrix):
                for j, value in enumerate(row):
                    ax.text(j, i, str(value), ha="center", va="center", fontsize=7,
                            color="white" if value > threshold else "black")
        fig.colorbar(display, ax=ax, label="Images"); fig.tight_layout()
        fig.savefig(path, dpi=160); plt.close(fig)

    def run(self) -> dict:
        """Fit enabled experiments and freeze finalists using validation only."""
        self._verify_data()
        c, n = self.config, len(self.classes)
        results, finalists = [], []
        if "cnn" in c["experiments"]:
            cnn_results = []
            for variant in c["cnn_variants"]:
                name = f"cnn_{variant['name']}"
                result = self._fit(name, lambda v=variant: build_cnn(
                    n, c["image_size"], v["filters"], v["dropout"], v["batch_norm"], c["seed"]),
                    optimizer=variant["optimizer"])
                cnn_results.append(result)
            # Macro-F1 is primary; cross-entropy resolves a tie deterministically.
            selected = min(cnn_results, key=lambda r: (-r["validation"]["macro_f1"],
                                                       r["validation"]["cross_entropy"], r["name"]))
            finalists.append(selected["name"])
            results.extend(cnn_results)
        if "autoencoder" in c["experiments"]:
            ae = self._fit("autoencoder", lambda: build_autoencoder(c["image_size"], c["encoder_filters"], c["seed"]),
                           reconstruct=True)
            results.append(ae)

            def pretrained_encoder_classifier():
                autoencoder = tf.keras.models.load_model(self.output_dir / "autoencoder" / "best.keras", compile=False)
                return build_encoder_classifier(n, c["image_size"], c["encoder_filters"],
                                                encoder=autoencoder.get_layer("encoder"),
                                                dropout=c["head_dropout"], seed=c["seed"])

            results.append(self._fit("encoder_pretrained", pretrained_encoder_classifier,
                                     pretraining_seconds=ae["train_seconds"]))
            results.append(self._fit("encoder_random", lambda: build_encoder_classifier(
                n, c["image_size"], c["encoder_filters"], dropout=c["head_dropout"], seed=c["seed"])))
            finalists.extend(["encoder_pretrained", "encoder_random"])
        if "mobilenet" in c["experiments"]:
            for pretrained in (True, False):
                name = "mobilenet_imagenet" if pretrained else "mobilenet_scratch"
                results.append(self._fit(name, lambda pre=pretrained: build_mobilenet(
                    n, c["image_size"], pre, c["mobile_alpha"], c["head_dropout"], c["seed"])))
                finalists.append(name)
        summary = {"fingerprint": self.fingerprint,
                   "selection_rule": "Highest validation macro-F1; tie: lower cross-entropy then name. "
                                     "Checkpoint within each run selected by validation loss.",
                   "finalists": finalists, "experiments": results,
                   "test_evaluated": (self.output_dir / "test_summary.json").exists()}
        locked_path = self.output_dir / "finalists.json"
        if locked_path.exists() and _read_json(locked_path)["finalists"] != finalists:
            raise ValueError("Finalist list already frozen and differs; use a new results directory")
        _save_json(locked_path, {"fingerprint": self.fingerprint, "finalists": finalists,
                               "selection_rule": summary["selection_rule"]})
        _save_json(self.output_dir / "training_summary.json", summary)
        comparison = []
        for row in results:
            if "accuracy" in row["validation"]:
                comparison.append({"model": row["name"], **row["validation"],
                                   "train_seconds": row["train_seconds"],
                                   "total_training_seconds": row["total_training_seconds"],
                                   "epochs_run": row["epochs_run"]})
        _csv(self.output_dir / "validation_comparison.csv", comparison,
             ["model", "accuracy", "macro_precision", "macro_recall", "macro_f1", "cross_entropy",
              "train_seconds", "total_training_seconds", "epochs_run"])
        return summary

    def evaluate(self) -> dict:
        """One explicit final evaluation of the frozen candidates on held-out data.

        Repeating this method returns the saved completed result; it cannot tune
        or select new models using test results. A partially interrupted evaluation
        can be retried for the same frozen models.
        """
        self._verify_data()
        locked = self.output_dir / "finalists.json"
        if not locked.is_file():
            raise ValueError("Run training first; no validation-selected finalists exist")
        finalists = _read_json(locked)
        if finalists["fingerprint"] != self.fingerprint:
            raise ValueError("Finalist provenance differs from the current experiment")
        complete = self.output_dir / "test_summary.json"
        for name in finalists["finalists"]:
            folder = self.output_dir / name
            record = _read_json(folder / "training.json")
            if record["fingerprint"] != self.fingerprint or record["model_sha256"] != _digest(folder / "best.keras"):
                raise ValueError(f"Finalist {name} changed after selection")
        if complete.exists():
            result = _read_json(complete)
            if result["fingerprint"] != self.fingerprint:
                raise ValueError("Saved test evaluation belongs to another experiment")
            return result
        _save_json(self.output_dir / "evaluation_environment.json", self.environment)
        rows = []
        for name in finalists["finalists"]:
            self._seed()
            folder = self.output_dir / name
            training = _read_json(folder / "training.json")
            model = tf.keras.models.load_model(folder / "best.keras", compile=False)
            start = time.perf_counter()
            metrics = self._score(model, "test", folder, "test")
            rows.append({"model": name, **metrics,
                         "train_seconds": training["train_seconds"],
                         "pretraining_seconds": training["pretraining_seconds"],
                         "total_training_seconds": training["total_training_seconds"],
                         "evaluation_seconds": time.perf_counter() - start,
                         "epochs_run": training["epochs_run"],
                         "parameters": training["parameters"],
                         "trainable_parameters": training["trainable_parameters"]})
        result = {"fingerprint": self.fingerprint, "finalists": finalists["finalists"],
                  "test_images": len(self.splits["test"]), "models": rows,
                  "evaluation_utc": datetime.now(timezone.utc).isoformat(),
                  "scope": "Single seed, selected Kaggle subset; not field-validation evidence."}
        _csv(self.output_dir / "test_comparison.csv", rows,
             ["model", "accuracy", "macro_precision", "macro_recall", "macro_f1", "cross_entropy",
              "train_seconds", "pretraining_seconds", "total_training_seconds", "epochs_run",
              "parameters", "trainable_parameters"])
        _save_json(complete, result)
        return result

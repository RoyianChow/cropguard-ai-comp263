"""Offline software checks, not measurements of leaf-disease performance.

Run: python -m unittest discover -s tests -p test_model_smoke.py -v
The generated RGB fixtures are disposable. They never enter project results.
"""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

TF_AVAILABLE = importlib.util.find_spec("tensorflow") is not None


@unittest.skipUnless(TF_AVAILABLE, "TensorFlow is required for model smoke checks")
class ModelSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tensorflow as tf
        cls.tf = tf
        tf.config.threading.set_inter_op_parallelism_threads(2)
        tf.config.threading.set_intra_op_parallelism_threads(2)

    def test_preprocessing_shapes_and_mobilenet_freezing(self):
        from leaf_project.models import build_autoencoder, build_mobilenet
        tf = self.tf
        tf.keras.utils.set_random_seed(42)
        autoencoder = build_autoencoder(32, (4, 8))
        sample = np.full((2, 32, 32, 3), 127.5, dtype="float32")
        reconstructed = autoencoder(sample, training=False).numpy()
        self.assertEqual(reconstructed.shape, sample.shape)
        self.assertTrue(np.all((reconstructed >= 0) & (reconstructed <= 1)))

        original_factory = tf.keras.applications.MobileNetV2
        requested_weights = []

        def offline_factory(**kwargs):
            requested_weights.append(kwargs["weights"])
            kwargs["weights"] = None  # Test freeze mechanics without downloading ImageNet.
            return original_factory(**kwargs)

        with patch.object(tf.keras.applications, "MobileNetV2", side_effect=offline_factory):
            frozen = build_mobilenet(2, 32, True, alpha=0.35)
            scratch = build_mobilenet(2, 32, False, alpha=0.35)
        self.assertEqual(requested_weights, ["imagenet", None])
        frozen_base = next(layer for layer in frozen.layers if isinstance(layer, tf.keras.Model))
        scratch_base = next(layer for layer in scratch.layers if isinstance(layer, tf.keras.Model))
        self.assertFalse(frozen_base.trainable)
        self.assertTrue(scratch_base.trainable)
        self.assertEqual(len(frozen_base.trainable_weights), 0)
        self.assertGreater(len(scratch_base.trainable_weights), 0)
        scaled = frozen.get_layer("mobilenet_scaling")(sample).numpy()
        np.testing.assert_allclose(scaled, 0, atol=1e-6)
        before = [weight.copy() for weight in frozen_base.get_weights()]
        frozen.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
        frozen.train_on_batch(sample, np.array([0, 1]))
        for old, new in zip(before, frozen_base.get_weights()):
            np.testing.assert_array_equal(old, new)
        scratch.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
        scratch.train_on_batch(sample, np.array([0, 1]))
        self.assertEqual(scratch(sample, training=False).shape, (2, 2))
        with tempfile.TemporaryDirectory(prefix="comp263-model-") as tmp:
            output = Path(tmp) / "model.keras"
            frozen.save(output)
            reloaded = tf.keras.models.load_model(output, compile=False)
            np.testing.assert_allclose(frozen(sample, training=False), reloaded(sample, training=False), atol=1e-6)

    def test_metrics_include_zero_prediction_classes(self):
        from leaf_project.training import classification_metrics
        metrics = classification_metrics([0, 0, 1, 1], [[.9, .1]] * 4, ["a", "b"])
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["macro_precision"], 0.25)
        self.assertEqual(metrics["macro_recall"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], 1 / 3)

    def test_training_selection_test_separation_and_resume(self):
        from leaf_project.data import prepare_dataset
        from leaf_project.training import ExperimentRunner
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory(prefix="comp263-pipeline-") as tmp:
            root = Path(tmp)
            for category in ("fixture_a", "fixture_b"):
                folder = root / "images" / category
                folder.mkdir(parents=True)
                for i in range(20):
                    pixels = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
                    Image.fromarray(pixels).save(folder / f"{i}.png")
            prepared = root / "prepared"
            prepare_dataset(root / "images", prepared, expected_classes=2)
            config = {"image_size": 32, "batch_size": 4, "epochs": 1,
                      "autoencoder_epochs": 1, "patience": 0, "augment": False,
                      "experiments": ["cnn", "autoencoder"], "encoder_filters": [4, 8],
                      "cnn_variants": [{"name": "fixture", "filters": [4, 8],
                                        "dropout": 0.0, "batch_norm": True, "optimizer": "adam"}],
                      "verbose": 0, "data_parallel_calls": 1, "prefetch_batches": 1}
            runner = ExperimentRunner(prepared / "manifest.csv", prepared / "classes.json", root / "results", config)
            summary = runner.run()
            self.assertEqual(set(summary["finalists"]), {"cnn_fixture", "encoder_pretrained", "encoder_random"})
            self.assertFalse(list((root / "results").rglob("test_metrics.json")))
            first_times = {p: p.stat().st_mtime_ns for p in (root / "results").rglob("best.keras")}
            runner.run()
            self.assertEqual(first_times, {p: p.stat().st_mtime_ns for p in first_times})
            result = runner.evaluate()
            self.assertEqual(len(result["models"]), 3)
            self.assertTrue((root / "results" / "test_comparison.csv").is_file())
            self.assertEqual(result, runner.evaluate())
            with self.assertRaisesRegex(ValueError, "different dataset/configuration/code"):
                ExperimentRunner(prepared / "manifest.csv", prepared / "classes.json", root / "results",
                                 {**config, "seed": 99})
            training = json.loads((root / "results" / "encoder_pretrained" / "training.json").read_text())
            self.assertGreater(training["pretraining_seconds"], 0)
            self.assertGreater(training["total_training_seconds"], training["train_seconds"])


if __name__ == "__main__":
    unittest.main()

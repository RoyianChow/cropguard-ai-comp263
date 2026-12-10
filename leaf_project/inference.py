"""Single-image inference using the preprocessing embedded in saved models."""
import json
from pathlib import Path

import numpy as np


def predict_image(model_path: Path, image_path: Path, classes_path: Path, top_k=3):
    import tensorflow as tf
    model = tf.keras.models.load_model(model_path, compile=False)
    names = json.loads(Path(classes_path).read_text(encoding="utf-8"))
    saved_classes = Path(model_path).parent / "classes.json"
    if not saved_classes.exists():
        raise ValueError("Missing model-side classes.json; preserve the class map with the checkpoint")
    if names != json.loads(saved_classes.read_text(encoding="utf-8")):
        raise ValueError("Class order differs from the class map saved with the model")
    if len(names) != model.output_shape[-1]:
        raise ValueError("Class map does not match model output size")
    height, width = model.input_shape[1:3]
    # Use TensorFlow's bilinear resize, matching the training input pipeline.
    pixels = tf.io.decode_image(tf.io.read_file(str(image_path)), channels=3,
                               expand_animations=False)
    pixels = tf.image.resize(pixels, [height, width], antialias=True)
    probabilities = np.asarray(model(pixels[None, ...], training=False))[0]
    indices = np.argsort(probabilities)[::-1][:top_k]
    return {
        "image": str(Path(image_path)),
        "predictions": [{"label": names[int(i)], "probability": float(probabilities[i])}
                        for i in indices],
        "scope": "Educational classifier for the 21 selected dataset classes; softmax scores are not calibrated confidence or a field diagnosis.",
    }

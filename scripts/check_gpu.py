"""Exercise actual cuDNN forward and gradient operations before a GPU study."""
import json
from pathlib import Path
import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
if not gpus:
    raise RuntimeError("TensorFlow did not register a GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
with tf.device("/GPU:0"):
    model = tf.keras.layers.Conv2D(8, 3, padding="same")
    x = tf.ones((2, 32, 32, 3))
    with tf.GradientTape() as tape:
        y = model(x)
        loss = tf.reduce_mean(y * y)
    gradients = tape.gradient(loss, model.trainable_variables)
    assert all(g is not None and bool(tf.reduce_all(tf.math.is_finite(g))) for g in gradients)
    assert "GPU:0" in y.device, y.device
result = {"tensorflow": tf.__version__, "device": y.device,
          "gpu_details": [tf.config.experimental.get_device_details(g) for g in gpus],
          "forward_and_gradient_finite": True}
print(json.dumps(result, indent=2))

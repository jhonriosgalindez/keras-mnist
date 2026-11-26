"""Training and evaluation pipeline for the production MNIST CNN."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential, callbacks, datasets, layers, optimizers

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "mnist_cnn.keras"
WEIGHTS_PATH = ARTIFACTS_DIR / "mnist_cnn_weights.npz"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def build_cnn_model() -> tf.keras.Model:
    """Build a compact, high-accuracy CNN with data augmentation for hand-drawn digits."""
    augmentation = Sequential(
        [
            layers.RandomRotation(0.08),
            layers.RandomTranslation(0.08, 0.08),
            layers.RandomZoom(0.08),
        ],
        name="data_augmentation",
    )

    model = Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            augmentation,
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Flatten(),
            layers.Dense(96, activation="relu"),
            layers.Dropout(0.35),
            layers.Dense(10, activation="softmax"),
        ],
        name="mnist_cnn",
    )

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate(epochs: int = 8, batch_size: int = 256) -> dict:
    """Train the CNN on MNIST, evaluate on the held-out test set, and save artifacts."""
    tf.keras.utils.set_random_seed(42)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    (x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()
    x_train = (x_train.astype("float32") / 255.0)[..., np.newaxis]
    x_test = (x_test.astype("float32") / 255.0)[..., np.newaxis]

    model = build_cnn_model()

    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=0.1,
        callbacks=cb_list,
        verbose=1,
    )

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    preds = np.argmax(model.predict(x_test, batch_size=256, verbose=0), axis=1)

    per_class_accuracy = {}
    for digit in range(10):
        mask = y_test == digit
        per_class_accuracy[str(digit)] = round(
            float(np.mean(preds[mask] == y_test[mask])), 4
        )

    model.save(MODEL_PATH)

    c1_w, c1_b = model.layers[1].get_weights()
    bn1_g, bn1_b, bn1_m, bn1_v = model.layers[2].get_weights()
    c2_w, c2_b = model.layers[4].get_weights()
    bn2_g, bn2_b, bn2_m, bn2_v = model.layers[5].get_weights()
    d1_w, d1_b = model.layers[9].get_weights()
    d2_w, d2_b = model.layers[11].get_weights()
    np.savez_compressed(
        WEIGHTS_PATH,
        c1_w=c1_w,
        c1_b=c1_b,
        bn1_g=bn1_g,
        bn1_b=bn1_b,
        bn1_m=bn1_m,
        bn1_v=bn1_v,
        c2_w=c2_w,
        c2_b=c2_b,
        bn2_g=bn2_g,
        bn2_b=bn2_b,
        bn2_m=bn2_m,
        bn2_v=bn2_v,
        d1_w=d1_w,
        d1_b=d1_b,
        d2_w=d2_w,
        d2_b=d2_b,
    )

    metrics = {
        "model_name": "MNIST CNN (BatchNorm + Augmentation)",
        "framework": f"TensorFlow {tf.__version__}",
        "parameters": int(model.count_params()),
        "epochs_trained": len(history.history["loss"]),
        "train_accuracy": round(float(history.history["accuracy"][-1]), 4),
        "val_accuracy": round(float(max(history.history["val_accuracy"])), 4),
        "test_accuracy": round(float(test_accuracy), 4),
        "test_loss": round(float(test_loss), 4),
        "per_class_accuracy": per_class_accuracy,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    results = train_and_evaluate()
    print("\nEntrenamiento completado:")
    print(json.dumps(results, indent=2))

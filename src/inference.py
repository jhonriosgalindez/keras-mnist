"""Model loading and low-latency inference service."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image

from src.preprocess import (
    encode_preview_base64,
    preprocess_pil_image,
    segment_digits_pil_image,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
DEFAULT_MODEL_PATH = ARTIFACTS_DIR / "mnist_cnn.keras"
DEFAULT_METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


class DigitClassifier:
    """Loads the trained Keras CNN and serves predictions with warm-up."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        metrics_path: Path = DEFAULT_METRICS_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)
        self.model: tf.keras.Model | None = None
        self.metrics: dict = {}

    def load(self) -> None:
        """Load the serialized Keras model and warm up the inference graph."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {self.model_path}. "
                "Run `python -m src.train` first."
            )

        self.model = tf.keras.models.load_model(self.model_path)
        # Warm-up call so the first HTTP request does not pay graph-tracing latency
        dummy = np.zeros((1, 28, 28, 1), dtype=np.float32)
        self.model.predict(dummy, verbose=0)

        if self.metrics_path.exists():
            self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def predict(self, image: Image.Image) -> dict:
        """Preprocess a PIL image and return predicted digit, probabilities, and latency."""
        if self.model is None:
            raise RuntimeError("Model is not loaded.")

        start = time.perf_counter()
        tensor, is_blank = preprocess_pil_image(image)
        preview = encode_preview_base64(tensor)

        if is_blank:
            return {
                "digit": None,
                "confidence": 0.0,
                "probabilities": [0.0] * 10,
                "is_blank": True,
                "processed_preview": preview,
                "latency_ms": round((time.perf_counter() - start) * 1000.0, 2),
            }

        probs = self.model.predict(tensor, verbose=0)[0].astype(float)
        digit = int(np.argmax(probs))
        confidence = float(probs[digit])
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return {
            "digit": digit,
            "confidence": round(confidence, 4),
            "probabilities": [round(float(p), 4) for p in probs],
            "is_blank": False,
            "processed_preview": preview,
            "latency_ms": latency_ms,
        }

    def predict_number(self, image: Image.Image) -> dict:
        """Segment a multi-digit PIL image and return the recognized integer and per-digit details."""
        if self.model is None:
            raise RuntimeError("Model is not loaded.")

        start = time.perf_counter()
        tensors = segment_digits_pil_image(image)
        if not tensors:
            return {
                "number": None,
                "digits": [],
                "confidence": 0.0,
                "is_blank": True,
                "latency_ms": round((time.perf_counter() - start) * 1000.0, 2),
            }

        batch = np.vstack(tensors)
        all_probs = self.model.predict(batch, verbose=0).astype(float)

        digits_info: list[dict] = []
        for tensor, probs in zip(tensors, all_probs):
            digit = int(np.argmax(probs))
            digits_info.append(
                {
                    "digit": digit,
                    "confidence": round(float(probs[digit]), 4),
                    "processed_preview": encode_preview_base64(tensor),
                }
            )

        number = int("".join(str(d["digit"]) for d in digits_info))
        overall_confidence = round(min(d["confidence"] for d in digits_info), 4)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return {
            "number": number,
            "digits": digits_info,
            "confidence": overall_confidence,
            "is_blank": False,
            "latency_ms": latency_ms,
        }

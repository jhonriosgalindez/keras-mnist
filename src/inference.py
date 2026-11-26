"""Model loading and low-latency NumPy inference service."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

from src.preprocess import (
    encode_preview_base64,
    preprocess_pil_image,
    segment_digits_pil_image,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
DEFAULT_MODEL_PATH = ARTIFACTS_DIR / "mnist_cnn_weights.npz"
DEFAULT_METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def _conv2d_relu(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    kh, kw = w.shape[:2]
    windows = sliding_window_view(x, (kh, kw), axis=(1, 2))
    out = np.einsum("nhwcij,ijco->nhwo", windows, w, optimize=True) + b
    return np.maximum(out, 0.0)


def _batch_norm(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    eps: float = 1e-3,
) -> np.ndarray:
    scale = gamma / np.sqrt(var + eps)
    offset = beta - mean * scale
    return x * scale + offset


def _max_pool2d(x: np.ndarray) -> np.ndarray:
    n, h, w, c = x.shape
    h2 = (h // 2) * 2
    w2 = (w // 2) * 2
    return x[:, :h2, :w2, :].reshape(n, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class DigitClassifier:
    """Loads exported CNN weights and serves low-latency NumPy predictions."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        metrics_path: Path = DEFAULT_METRICS_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)
        self.weights: dict[str, np.ndarray] | None = None
        self.metrics: dict = {}

    def load(self) -> None:
        """Load serialized NumPy weights and model metrics."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Weights file not found at {self.model_path}. "
                "Run `python -m src.train` first."
            )

        with np.load(self.model_path) as data:
            self.weights = {k: data[k].astype(np.float32) for k in data.files}

        # Warm-up call
        self._forward(np.zeros((1, 28, 28, 1), dtype=np.float32))

        if self.metrics_path.exists():
            self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))

    @property
    def is_ready(self) -> bool:
        return self.weights is not None

    def _forward(self, batch: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Model weights are not loaded.")

        w = self.weights
        x = _conv2d_relu(batch, w["c1_w"], w["c1_b"])
        x = _batch_norm(x, w["bn1_g"], w["bn1_b"], w["bn1_m"], w["bn1_v"])
        x = _max_pool2d(x)

        x = _conv2d_relu(x, w["c2_w"], w["c2_b"])
        x = _batch_norm(x, w["bn2_g"], w["bn2_b"], w["bn2_m"], w["bn2_v"])
        x = _max_pool2d(x)

        x = x.reshape(x.shape[0], -1)
        x = np.maximum(x @ w["d1_w"] + w["d1_b"], 0.0)
        return _softmax(x @ w["d2_w"] + w["d2_b"]).astype(float)

    def predict(self, image: Image.Image) -> dict:
        """Preprocess a PIL image and return predicted digit, probabilities, and latency."""
        if self.weights is None:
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

        probs = self._forward(tensor)[0]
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
        if self.weights is None:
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

        all_probs = self._forward(np.vstack(tensors))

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

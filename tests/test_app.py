"""Automated tests for preprocessing, inference, and FastAPI endpoints."""

from __future__ import annotations

import base64
from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app import app
from src.preprocess import decode_base64_image, preprocess_pil_image, segment_digits_pil_image


def _make_digit_image(bg: str = "black", fg: str = "white") -> Image.Image:
    """Create a synthetic '1' digit image for testing."""
    img = Image.new("RGB", (200, 200), color=bg)
    draw = ImageDraw.Draw(img)
    draw.line([(100, 35), (100, 165)], fill=fg, width=18)
    return img


def _image_to_data_url(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def test_preprocess_blank_image() -> None:
    blank = Image.new("RGB", (200, 200), color="black")
    tensor, is_blank = preprocess_pil_image(blank)
    assert is_blank is True
    assert tensor.shape == (1, 28, 28, 1)
    assert float(np.sum(tensor)) == 0.0


def test_preprocess_light_background_auto_inverts() -> None:
    img = _make_digit_image(bg="white", fg="black")
    tensor, is_blank = preprocess_pil_image(img)
    assert is_blank is False
    assert tensor.shape == (1, 28, 28, 1)
    assert float(tensor.max()) <= 1.0
    assert float(tensor.min()) >= 0.0
    # Border should remain dark (0) after auto-inversion
    assert float(tensor[0, 0, 0, 0]) == 0.0


def test_decode_base64_roundtrip() -> None:
    img = _make_digit_image()
    data_url = _image_to_data_url(img)
    decoded = decode_base64_image(data_url)
    assert decoded.size == (200, 200)


def test_api_endpoints() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "model_loaded": True}

        index = client.get("/")
        assert index.status_code == 200
        assert "Clasificador de dígitos MNIST" in index.text

        edu = client.get("/education")
        assert edu.status_code == 200
        assert "Aprende los números" in edu.text

        maths = client.get("/maths")
        assert maths.status_code == 200
        assert "Práctica de matemáticas" in maths.text

        metrics = client.get("/api/metrics")
        assert metrics.status_code == 200
        assert metrics.json()["test_accuracy"] > 0.98

        # Blank canvas prediction
        blank_url = _image_to_data_url(Image.new("RGB", (200, 200), color="black"))
        blank_res = client.post("/api/predict", json={"image": blank_url})
        assert blank_res.status_code == 200
        assert blank_res.json()["is_blank"] is True
        assert blank_res.json()["digit"] is None

        # Digit '1' prediction
        digit_url = _image_to_data_url(_make_digit_image())
        pred_res = client.post("/api/predict", json={"image": digit_url})
        assert pred_res.status_code == 200
        body = pred_res.json()
        assert body["is_blank"] is False
        assert body["digit"] == 1
        assert len(body["probabilities"]) == 10
        assert body["confidence"] > 0.5

        # File upload prediction
        buf = BytesIO()
        _make_digit_image().save(buf, format="PNG")
        buf.seek(0)
        file_res = client.post(
            "/api/predict-file",
            files={"file": ("digit.png", buf, "image/png")},
        )
        assert file_res.status_code == 200
        assert file_res.json()["digit"] == 1

        # Multi-digit segmentation and prediction
        two_digits = Image.new("RGB", (300, 180), color="black")
        draw = ImageDraw.Draw(two_digits)
        draw.line([(80, 30), (80, 150)], fill="white", width=16)
        draw.line([(210, 30), (210, 150)], fill="white", width=16)
        assert len(segment_digits_pil_image(two_digits)) == 2

        num_res = client.post(
            "/api/predict-number",
            json={"image": _image_to_data_url(two_digits)},
        )
        assert num_res.status_code == 200
        num_body = num_res.json()
        assert num_body["is_blank"] is False
        assert num_body["number"] == 11
        assert len(num_body["digits"]) == 2

        blank_num = client.post("/api/predict-number", json={"image": blank_url})
        assert blank_num.status_code == 200
        assert blank_num.json()["is_blank"] is True
        assert blank_num.json()["number"] is None

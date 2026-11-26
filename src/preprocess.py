"""Image preprocessing utilities following the MNIST centering protocol."""

from __future__ import annotations

import base64
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps


def decode_base64_image(data_url: str) -> Image.Image:
    """Decode a base64-encoded image (with or without data URL prefix)."""
    if "," in data_url:
        _, encoded = data_url.split(",", 1)
    else:
        encoded = data_url

    raw_bytes = base64.b64decode(encoded)
    image = Image.open(BytesIO(raw_bytes))

    # Composite transparent images onto a black background so strokes stay visible
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        image = Image.alpha_composite(background, rgba).convert("RGB")

    return image


def _is_light_background(arr: np.ndarray) -> bool:
    """Detect whether the image has a light background by inspecting its border."""
    if arr.shape[0] < 4 or arr.shape[1] < 4:
        return float(np.mean(arr)) > 127.0

    border = np.concatenate([
        arr[0, :],
        arr[-1, :],
        arr[:, 0],
        arr[:, -1],
    ])
    return float(np.mean(border)) > 127.0


def _center_by_mass(canvas: np.ndarray) -> np.ndarray:
    """Shift a 28x28 digit array so its center of mass aligns with (14, 14)."""
    total_mass = float(np.sum(canvas))
    if total_mass <= 0.0:
        return canvas

    rows, cols = np.indices(canvas.shape)
    cy = float(np.sum(rows * canvas) / total_mass)
    cx = float(np.sum(cols * canvas) / total_mass)

    shift_y = int(round(14.0 - cy))
    shift_x = int(round(14.0 - cx))

    shifted = np.zeros_like(canvas)
    src_y_start = max(0, -shift_y)
    src_y_end = min(28, 28 - shift_y)
    src_x_start = max(0, -shift_x)
    src_x_end = min(28, 28 - shift_x)

    dst_y_start = max(0, shift_y)
    dst_y_end = dst_y_start + (src_y_end - src_y_start)
    dst_x_start = max(0, shift_x)
    dst_x_end = dst_x_start + (src_x_end - src_x_start)

    if src_y_end > src_y_start and src_x_end > src_x_start:
        shifted[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = canvas[
            src_y_start:src_y_end, src_x_start:src_x_end
        ]

    return shifted


def _prepare_gray_array(image: Image.Image) -> np.ndarray:
    """Convert a PIL image to a denoised float32 grayscale array with dark background."""
    gray = ImageOps.grayscale(image)
    arr = np.asarray(gray, dtype=np.float32)

    if _is_light_background(arr):
        arr = 255.0 - arr

    # Suppress faint compression or anti-aliasing noise
    arr[arr < 20.0] = 0.0
    return arr


def _crop_and_center_digit(cropped: np.ndarray) -> np.ndarray:
    """Scale a cropped digit array to 20x20 and center it in a (1, 28, 28, 1) tensor."""
    height, width = cropped.shape
    scale = 20.0 / max(height, width)
    new_h = max(1, int(round(height * scale)))
    new_w = max(1, int(round(width * scale)))

    resized = Image.fromarray(cropped.astype(np.uint8), mode="L").resize(
        (new_w, new_h), Image.Resampling.LANCZOS
    )
    resized_arr = np.asarray(resized, dtype=np.float32)

    canvas = np.zeros((28, 28), dtype=np.float32)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized_arr
    centered = _center_by_mass(canvas)

    normalized = np.clip(centered / 255.0, 0.0, 1.0).astype(np.float32)
    return normalized.reshape(1, 28, 28, 1)


def preprocess_pil_image(image: Image.Image) -> tuple[np.ndarray, bool]:
    """Convert an arbitrary PIL image into a normalized (1, 28, 28, 1) MNIST tensor.

    Returns:
        Tuple of (tensor, is_blank) where tensor has shape (1, 28, 28, 1) and
        values in [0.0, 1.0].
    """
    arr = _prepare_gray_array(image)

    ys, xs = np.where(arr > 0.0)
    if len(ys) == 0 or len(xs) == 0:
        return np.zeros((1, 28, 28, 1), dtype=np.float32), True

    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    x_min, x_max = int(xs.min()), int(xs.max()) + 1
    cropped = arr[y_min:y_max, x_min:x_max]

    return _crop_and_center_digit(cropped), False


def segment_digits_pil_image(image: Image.Image) -> list[np.ndarray]:
    """Segment a multi-digit image left-to-right into (1, 28, 28, 1) MNIST tensors."""
    arr = _prepare_gray_array(image)
    col_has_ink = np.any(arr > 0.0, axis=0)
    if not np.any(col_has_ink):
        return []

    # Find contiguous horizontal spans of ink
    padded = np.concatenate(([False], col_has_ink, [False]))
    starts = np.where(~padded[:-1] & padded[1:])[0]
    ends = np.where(padded[:-1] & ~padded[1:])[0]

    tensors: list[np.ndarray] = []
    for x_min, x_max in zip(starts, ends):
        col_slice = arr[:, x_min:x_max]
        ys = np.where(np.any(col_slice > 0.0, axis=1))[0]
        if len(ys) == 0:
            continue
        y_min, y_max = int(ys.min()), int(ys.max()) + 1
        cropped = arr[y_min:y_max, int(x_min) : int(x_max)]

        # Ignore tiny stray dots when other strokes exist
        if np.count_nonzero(cropped) < 8 and len(starts) > 1:
            continue

        tensors.append(_crop_and_center_digit(cropped))

    return tensors


def encode_preview_base64(tensor: np.ndarray) -> str:
    """Encode a (1, 28, 28, 1) normalized tensor as a PNG data URL."""
    pixels = np.clip(tensor.reshape(28, 28) * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(pixels, mode="L")
    buf = BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"

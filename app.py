"""FastAPI production web server for the MNIST Digit Classifier."""

from __future__ import annotations

from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from src.inference import DigitClassifier
from src.preprocess import decode_base64_image

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

classifier = DigitClassifier()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    classifier.load()
    yield


app = FastAPI(
    title="MNIST Digit Classifier API",
    description="Servicio web de producción para reconocimiento de dígitos escritos a mano con Keras/TensorFlow.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class CanvasPredictRequest(BaseModel):
    image: str = Field(..., min_length=1, description="Base64 encoded image or data URL")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/education", include_in_schema=False)
def serve_education() -> FileResponse:
    return FileResponse(STATIC_DIR / "education.html")


@app.get("/maths", include_in_schema=False)
def serve_maths() -> FileResponse:
    return FileResponse(STATIC_DIR / "maths.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": classifier.is_ready}


@app.get("/api/metrics")
def get_metrics() -> dict:
    if not classifier.metrics:
        raise HTTPException(status_code=404, detail="Model metrics not found.")
    return classifier.metrics


@app.post("/api/predict")
def predict_from_base64(payload: CanvasPredictRequest) -> dict:
    try:
        image = decode_base64_image(payload.image)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc

    return classifier.predict(image)


@app.post("/api/predict-number")
def predict_number_from_base64(payload: CanvasPredictRequest) -> dict:
    try:
        image = decode_base64_image(payload.image)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc

    return classifier.predict_number(image)


@app.post("/api/predict-file")
async def predict_from_file(file: UploadFile = File(...)) -> dict:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    try:
        image = Image.open(BytesIO(contents))
        if image.mode in ("RGBA", "LA") or (
            image.mode == "P" and "transparency" in image.info
        ):
            rgba = image.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            image = Image.alpha_composite(bg, rgba).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Unsupported or corrupted image.") from exc

    return classifier.predict(image)

import os
import tempfile
from contextlib import asynccontextmanager
from typing import List

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from google.cloud import storage
from pydantic import BaseModel, Field

from models.system_a_cnn import build_system_a_model

MODEL_URI = os.environ.get("MODEL_URI", "")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1")

model: nn.Module | None = None


class PredictRequest(BaseModel):
    # Shape (4, 256): [BVP_32hz, ACC_X, ACC_Y, ACC_Z], already per-window normalized
    window: List[List[float]] = Field(..., description="4x256 float array")


class PredictResponse(BaseModel):
    predicted_bpm: float
    model_version: str
    model_uri: str


def _download_gcs_uri(uri: str, dest_path: str) -> None:
    if not uri.startswith("gs://"):
        raise ValueError(f"MODEL_URI must start with gs://, got: {uri}")
    bucket_name, blob_name = uri[5:].split("/", 1)
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    bucket.blob(blob_name).download_to_filename(dest_path)


def _extract_state_dict(checkpoint: object) -> dict:
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
        return checkpoint
    raise ValueError("Unsupported checkpoint format")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if not MODEL_URI:
        raise RuntimeError("MODEL_URI environment variable is required")

    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        _download_gcs_uri(MODEL_URI, tmp.name)
        checkpoint = torch.load(tmp.name, map_location="cpu")
        state_dict = _extract_state_dict(checkpoint)

        net = build_system_a_model(in_channels=4)
        net.load_state_dict(state_dict)
        net.eval()
        model = net
    yield


app = FastAPI(title="System A BPM Inference API", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_version": MODEL_VERSION,
        "model_uri": MODEL_URI,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    arr = np.asarray(req.window, dtype=np.float32)
    if arr.shape != (4, 256) or not np.isfinite(arr).all():
        raise HTTPException(
            status_code=400,
            detail=f"Expected finite window of shape (4, 256), got {arr.shape}",
        )

    tensor = torch.from_numpy(arr).unsqueeze(0)  # (1, 4, 256)
    with torch.no_grad():
        pred = model(tensor).squeeze().item()

    return PredictResponse(
        predicted_bpm=float(pred),
        model_version=MODEL_VERSION,
        model_uri=MODEL_URI,
    )
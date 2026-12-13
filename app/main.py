from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
import joblib
import numpy as np
import pandas as pd

from app.schemas import NicheFeatures, PredictResponse

FEATURE_COLUMNS = [
    "category_slug",
    "brand",
    "min_price",
    "price_ratio_to_cat",
    "rating",
    "reviews_count",
    "reviews_gain_prev_7d",
]


def _load_model(model_path: str):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at: {path}")
    return joblib.load(path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.getenv("MODEL_PATH", "models/model.joblib")
    app.state.model_path = model_path
    app.state.model = _load_model(model_path)
    yield


app = FastAPI(
    title="Kaspi 7-Day Reviews Gain Regressor API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request):
    loaded = getattr(request.app.state, "model", None) is not None
    return {
        "status": "ok" if loaded else "degraded",
        "model_path": getattr(request.app.state, "model_path", ""),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: NicheFeatures, request: Request):
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    row = pd.DataFrame([payload.model_dump()])[FEATURE_COLUMNS]
    raw_pred = float(model.predict(row)[0])
    clipped_pred = round(max(0.0, raw_pred), 4)

    return PredictResponse(
        predicted_reviews_gain_7d=clipped_pred,
        model_path=request.app.state.model_path,
    )

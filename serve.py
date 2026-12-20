import os
import pickle
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.environ.get("MODEL_PATH", "/app/artifacts/model.pkl")

_model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            f"Model not found: {MODEL_PATH}. "
            f"Сначала должен успешно завершиться сервис 'train'."
        )
    with open(MODEL_PATH, "rb") as f:
        _model = pickle.load(f)
    print(f"Loaded model from {MODEL_PATH}: {type(_model).__name__}", flush=True)
    print(f"Pipeline steps: {list(_model.named_steps.keys())}", flush=True)
    yield
    _model = None


app = FastAPI(
    title="Listings Price Predictor",
    description="Возвращает предсказанную цену",
    version="1.0.0",
    lifespan=lifespan,
)


class ListingFeatures(BaseModel):

    listing_id: int = Field(..., examples=[2145993])
    snapshot_date: str = Field(..., examples=["2026-09-17"])
    latitude: float = Field(..., examples=[51.5111])
    longitude: float = Field(..., examples=[-0.19825])
    accommodates: int = Field(..., examples=[2])
    bathrooms: float | None = Field(None, examples=[1.0])
    bedrooms: float | None = Field(None, examples=[1.0])
    beds: float | None = Field(None, examples=[1.0])
    minimum_nights: float = Field(..., examples=[4.0])
    neighbourhood_cleansed: str = Field(..., examples=["Kensington and Chelsea"])
    property_type: str = Field(..., examples=["Entire rental unit"])
    room_type: str = Field(..., examples=["Entire home/apt"])


class PredictionResponse(BaseModel):
    price: float


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: ListingFeatures) -> PredictionResponse:
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    df = pd.DataFrame([features.model_dump()])
    try:
        price = float(_model.predict(df)[0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")
    return PredictionResponse(price=round(price, 2))
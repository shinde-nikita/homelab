"""FastAPI service for the saved house price model and web interface."""

from __future__ import annotations

import json
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "app" / "static"
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "house_price_model.joblib"))
METADATA_PATH = Path(os.getenv("MODEL_METADATA_PATH", ROOT / "models" / "house_price_model_metadata.json"))


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bedrooms: float = Field(gt=0, le=20)
    bathrooms: float = Field(gt=0, le=15)
    sqft_living: int = Field(gt=0, le=50000)
    sqft_lot: int = Field(gt=0, le=2_000_000)
    floors: float = Field(gt=0, le=10)
    waterfront: int = Field(ge=0, le=1)
    view: int = Field(ge=0, le=4)
    condition: int = Field(ge=1, le=5)
    sqft_above: int = Field(gt=0, le=50000)
    sqft_basement: int = Field(ge=0, le=50000)
    yr_built: int = Field(ge=1800, le=2100)
    yr_renovated: int = Field(ge=0, le=2100, description="Use 0 if never renovated")
    city: str = Field(min_length=1, max_length=80)
    statezip: str = Field(pattern=r"^WA \d{5}$")
    sale_month: Literal[5, 6, 7]

    @model_validator(mode="after")
    def validate_property_constraints(self) -> PredictionRequest:
        if self.sqft_above + self.sqft_basement > self.sqft_living:
            raise ValueError("sqft_above + sqft_basement must not exceed sqft_living")
        if self.yr_renovated != 0 and self.yr_renovated < self.yr_built:
            raise ValueError("yr_renovated must be 0 or greater than or equal to yr_built")
        return self


@asynccontextmanager
async def lifespan(application: FastAPI):
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")
    if not METADATA_PATH.is_file():
        raise RuntimeError(f"Model metadata file not found: {METADATA_PATH}")
    application.state.model = joblib.load(MODEL_PATH)
    application.state.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    prep = application.state.model.named_steps["prep"]
    encoder = prep.named_transformers_["categorical"].named_steps["encoder"]
    application.state.locations = {
        "cities": [str(value) for value in encoder.categories_[0]],
        "statezips": [str(value) for value in encoder.categories_[1]],
    }
    yield


app = FastAPI(
    title="House Price Predictor API",
    version="1.0.0",
    description="A FastAPI service for the saved historical King County house price regression pipeline.",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health", tags=["system"])
def health() -> dict:
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}


@app.get("/api/options", tags=["model"])
def options() -> dict:
    """Return categories learned from training so the UI can use valid values."""
    locations = app.state.locations
    return {
        **locations,
        "sale_months": [
            {"value": 5, "label": "May 2014"},
            {"value": 6, "label": "June 2014"},
            {"value": 7, "label": "July 2014"},
        ],
    }


@app.get("/api/model-info", tags=["model"])
def model_info() -> dict:
    metadata = app.state.metadata
    metrics = metadata.get("holdout_metrics", {})
    return {
        "name": "King County House Price Predictor",
        "algorithm": metadata.get("selected_model"),
        "alpha": metadata.get("selected_alpha"),
        "target": metadata.get("target"),
        "trained_rows": metadata.get("rows_used"),
        "training_period": "2014-05-02 to 2014-07-10",
        "holdout_metrics": metrics,
        "limitations": [
            "Trained on historical 2014 King County sales; it does not represent today's market.",
            "The holdout R² is negative and extreme homes can receive very inaccurate estimates.",
            "Use as a machine learning demonstration, not as a valuation or financial decision tool.",
        ],
    }


@app.post("/api/predict", tags=["prediction"])
def predict(payload: PredictionRequest) -> dict:
    locations = app.state.locations
    if payload.city not in locations["cities"]:
        raise HTTPException(status_code=422, detail="Choose a city listed in the training data.")
    if payload.statezip not in locations["statezips"]:
        raise HTTPException(status_code=422, detail="Choose a Washington ZIP code listed in the training data.")

    features = payload.model_dump(exclude={"sale_month"})
    features["sale_year"] = 2014
    features["sale_month"] = payload.sale_month
    row = pd.DataFrame([features])
    log_price = float(app.state.model.predict(row)[0])
    try:
        price = math.expm1(log_price)
    except OverflowError as exc:
        raise HTTPException(status_code=422, detail="The model returned an out-of-range estimate for these inputs.") from exc
    if not math.isfinite(price) or price < 0:
        raise HTTPException(status_code=422, detail="The model returned an invalid estimate for these inputs.")
    return {
        "predicted_price": round(price, 2),
        "currency": "USD",
        "display": f"${price:,.0f}",
        "model": app.state.metadata.get("selected_model"),
        "target_transform": "expm1 applied to the model's log1p(price) prediction",
        "training_period": "2014-05-02 to 2014-07-10",
        "notice": "Historical learning estimate; not a current market valuation.",
    }

"""Stateful CTR scoring service.

    uvicorn serve.app:app --host 0.0.0.0 --port 8000

POST /predict   score one impression (point shown for a search); the impression stays "pending"
POST /feedback  report whether it was clicked -> live counters and the rolling recalibration are updated
GET  /stats     history size, global CTR, pending impressions
GET  /health    liveness + model version

Timestamps: naive values are taken as Iran local time (as in the training data); timezone-aware values are
converted to Asia/Tehran. If `time` is omitted the server's current time is used.
"""
import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.online import Scorer

ART_DIR = Path(os.environ.get("NESHAN_ARTIFACTS", "artifacts/serving"))
RESUME = os.environ.get("NESHAN_RESUME", "1") == "1"          # continue from state_live.joblib if it exists
SAVE_ON_EXIT = os.environ.get("NESHAN_SAVE_ON_EXIT", "1") == "1"
LOCAL_TZ = ZoneInfo("Asia/Tehran")
_scorer: Scorer | None = None


def get_scorer() -> Scorer:
    if _scorer is None:
        raise HTTPException(503, "model not loaded")
    return _scorer


def to_local_naive(ts: datetime | None) -> pd.Timestamp:
    if ts is None:
        return pd.Timestamp.now(tz=LOCAL_TZ).tz_localize(None)
    t = pd.Timestamp(ts)
    return t.tz_convert(LOCAL_TZ).tz_localize(None) if t.tzinfo is not None else t


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _scorer
    _scorer = Scorer.load(ART_DIR, resume=RESUME)
    yield
    if SAVE_ON_EXIT:
        _scorer.save_state(ART_DIR / "state_live.joblib")      # keep learned counters across restarts


app = FastAPI(title="Neshan CTR service", version="1.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    query: str = Field(..., description="raw search text")
    point_id: int = Field(..., description="id of the point that is shown for this search")
    lat: float = Field(..., ge=-90, le=90, description="search location")
    lon: float = Field(..., ge=-180, le=180)
    time: datetime | None = None
    search_id: str | None = Field(None, description="client-side id; generated if omitted")


class PredictResponse(BaseModel):
    search_id: str
    ctr: float = Field(..., description="calibrated click probability (rolling 24h rescaling applied)")
    ctr_raw: float = Field(..., description="raw model output")
    rolling_scale: float
    model_version: str


class FeedbackRequest(BaseModel):
    search_id: str
    clicked: bool


class FeedbackResponse(BaseModel):
    search_id: str
    history_size: int


@app.get("/health")
def health():
    s = get_scorer()
    return {"status": "ok", "model_version": s.meta["model_version"], "data_end": s.meta["data_end"]}


@app.get("/stats")
def stats():
    return get_scorer().stats()


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    s = get_scorer()
    if not s.feat.known(req.point_id):
        raise HTTPException(404, f"unknown point_id {req.point_id}")
    try:
        return s.predict(req.query, req.point_id, req.lat, req.lon, to_local_naive(req.time), req.search_id)
    except KeyError as e:
        raise HTTPException(409, str(e).strip("'\""))


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(req: FeedbackRequest):
    try:
        return get_scorer().feedback(req.search_id, req.clicked)
    except KeyError:
        raise HTTPException(404, f"no pending impression for search_id {req.search_id} (unknown or already reported)")

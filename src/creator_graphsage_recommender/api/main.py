"""FastAPI entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn

from creator_graphsage_recommender.core.logging_utils import get_logger
from creator_graphsage_recommender.core.settings import get_settings
from creator_graphsage_recommender.inference.service import RecommendationService

LOGGER = get_logger(__name__)
SETTINGS = get_settings()
SERVICE = RecommendationService(SETTINGS)


class RecommendationRequest(BaseModel):
    userId: str = Field(min_length=1)
    limit: int = Field(default=SETTINGS.default_limit, ge=1, le=SETTINGS.max_recommendations)


@asynccontextmanager
async def lifespan(app: FastAPI):
    SERVICE.registry.refresh(force=True)
    yield


app = FastAPI(
    title="GraphSAGE Creator Recommender",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, object]:
    return SERVICE.health()


@app.get("/artifact-status")
async def artifact_status() -> dict[str, object]:
    return SERVICE.registry.status()


@app.post("/artifact-refresh")
async def artifact_refresh() -> dict[str, object]:
    loaded = SERVICE.registry.refresh(force=True)
    return {
        "status": "refreshed",
        "version": loaded.version,
        "loaded_at": loaded.loaded_at,
    }


@app.post("/")
@app.post("/recommend")
async def recommend(payload: RecommendationRequest) -> dict[str, object]:
    try:
        return SERVICE.recommend(payload.userId, payload.limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        LOGGER.exception("Recommendation failure")
        raise HTTPException(status_code=500, detail="Internal server error") from exc


def run() -> None:
    uvicorn.run(app, host="0.0.0.0", port=8080, workers=1)

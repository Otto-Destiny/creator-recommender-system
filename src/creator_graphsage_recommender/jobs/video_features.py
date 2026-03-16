"""Incremental video text embedding job."""

from __future__ import annotations

from datetime import datetime, timezone

from fastembed import TextEmbedding
import polars as pl

from creator_graphsage_recommender.core.feature_engineering import ensure_datetime
from creator_graphsage_recommender.core.logging_utils import get_logger
from creator_graphsage_recommender.core.repository import SourceRepository
from creator_graphsage_recommender.core.settings import AppSettings, get_settings
from creator_graphsage_recommender.core.storage import ObjectStore, latest_or_default_feature_manifest

LOGGER = get_logger(__name__)
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"


def _normalize_records(records: list[dict[str, object]]) -> pl.DataFrame:
    rows = []
    for item in records:
        rows.append(
            {
                "ItemID": str(item.get("_id", "")),
                "CreatorID": str(item.get("UserID", "")),
                "Category": item.get("Category") or "general",
                "Description": item.get("Description") or "",
                "LlmDescription": item.get("LlmDescription") or "",
                "Views": int(item.get("Views") or 0),
                "createdAt": item.get("createdAt"),
            }
        )
    frame = pl.DataFrame(rows)
    frame = ensure_datetime(frame, "createdAt")
    return frame


def _with_embeddings(frame: pl.DataFrame) -> pl.DataFrame:
    if frame.is_empty():
        return frame

    model = TextEmbedding(model_name=EMBEDDING_MODEL_NAME)
    texts = (
        frame.select(
            (
                pl.col("Category").fill_null("general")
                + pl.lit(" ")
                + pl.col("Description").fill_null("")
                + pl.lit(" ")
                + pl.col("LlmDescription").fill_null("")
            ).alias("embedding_text")
        )["embedding_text"]
        .to_list()
    )
    vectors = list(model.embed(texts))
    return frame.with_columns(pl.Series("video_embedding", vectors).cast(pl.Array(pl.Float32, 384)))


def run(settings: AppSettings | None = None, limit: int | None = None) -> dict[str, object]:
    resolved = settings or get_settings()
    store = ObjectStore(resolved)
    repository = SourceRepository(resolved)
    manifest = latest_or_default_feature_manifest(store)

    watermark_raw = manifest.get("video_embeddings_watermark")
    watermark = None
    if watermark_raw:
        watermark = datetime.fromisoformat(watermark_raw)
    existing = pl.DataFrame()
    try:
        existing = store.load_parquet(resolved.video_embeddings_key)
    except FileNotFoundError:
        LOGGER.info("Starting video embeddings from an empty store")

    incoming = _normalize_records(repository.fetch_active_videos_since(watermark, limit))
    incoming = _with_embeddings(incoming)
    if incoming.is_empty():
        return {
            "status": "skipped",
            "reason": "no_new_videos",
            "total_rows": len(existing),
        }

    combined = incoming if existing.is_empty() else pl.concat([existing, incoming], how="vertical")
    combined = ensure_datetime(combined, "createdAt").unique(subset=["ItemID"], keep="last")
    combined = combined.sort("createdAt")
    store.save_parquet(combined, resolved.video_embeddings_key)

    latest_timestamp = combined.select(pl.col("createdAt").max()).item()
    manifest["video_embeddings_watermark"] = latest_timestamp.isoformat() if latest_timestamp else ""
    manifest["video_embeddings_rows"] = len(combined)
    manifest["video_embeddings_updated_at"] = datetime.now(timezone.utc).isoformat()
    store.save_json(manifest, resolved.feature_manifest_key)

    return {
        "status": "success",
        "new_rows": len(incoming),
        "total_rows": len(combined),
    }

"""Creator feature store builder."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl

from creator_graphsage_recommender.core.feature_engineering import ensure_datetime, stable_bucket
from creator_graphsage_recommender.core.logging_utils import get_logger
from creator_graphsage_recommender.core.repository import SourceRepository
from creator_graphsage_recommender.core.settings import AppSettings, get_settings
from creator_graphsage_recommender.core.storage import ObjectStore, latest_or_default_feature_manifest

LOGGER = get_logger(__name__)
MAX_HISTORY_VIDEOS = 50


def _profile_frame(rows: list[dict[str, object]]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(
            schema={
                "CreatorID": pl.Utf8,
                "Name": pl.Utf8,
                "UserName": pl.Utf8,
                "ProfileImageURL": pl.Utf8,
                "Location": pl.Utf8,
                "Region": pl.Utf8,
                "Continent": pl.Utf8,
                "FollowersCount": pl.Int64,
                "IsVerified": pl.Boolean,
                "IsPlusVerified": pl.Boolean,
                "AccountStatus": pl.Utf8,
                "AllowFollowing": pl.Boolean,
                "createdAt": pl.Datetime,
                "LastActiveTime": pl.Datetime,
            }
        )

    cleaned = []
    for row in rows:
        cleaned.append(
            {
                "CreatorID": str(row.get("UserID", "")),
                "Name": row.get("Name") or row.get("UserName") or "Unknown",
                "UserName": row.get("UserName") or "",
                "ProfileImageURL": row.get("ProfileImageURL") or row.get("ProfileImage") or "",
                "Location": row.get("Location") or "",
                "Region": row.get("Region") or "",
                "Continent": row.get("Continent") or "",
                "FollowersCount": int(row.get("FollowersCount") or 0),
                "IsVerified": bool(row.get("IsVerified") or False),
                "IsPlusVerified": bool(row.get("IsPlusVerified") or False),
                "AccountStatus": row.get("AccountStatus") or "unknown",
                "AllowFollowing": bool(row.get("AllowFollowing", True)),
                "createdAt": row.get("createdAt"),
                "LastActiveTime": row.get("LastActiveTime"),
            }
        )
    frame = pl.DataFrame(cleaned)
    frame = ensure_datetime(frame, "createdAt")
    frame = ensure_datetime(frame, "LastActiveTime")
    return frame


def _aggregate_video_stats(video_rows: list[dict[str, object]]) -> pl.DataFrame:
    frame = pl.DataFrame(
        {
            "CreatorID": [str(item.get("UserID", "")) for item in video_rows],
            "Views": [int(item.get("Views") or 0) for item in video_rows],
            "Category": [(item.get("Category") or "general") for item in video_rows],
            "createdAt": [item.get("createdAt") for item in video_rows],
        }
    )
    frame = ensure_datetime(frame, "createdAt")
    now = datetime.now(timezone.utc)
    three_days = now - timedelta(days=3)
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    last_month_end = month_start - timedelta(days=1)
    last_month_start = last_month_end.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    return frame.group_by("CreatorID").agg(
        [
            pl.len().alias("TotalVideoCount"),
            pl.col("Views").sum().alias("total_views"),
            pl.col("createdAt").max().alias("last_upload_ts"),
            (pl.col("createdAt") >= three_days).sum().alias("VideosLast3Days"),
            (pl.col("createdAt") >= month_start).sum().alias("VideosThisMonth"),
            (
                (pl.col("createdAt") >= last_month_start) & (pl.col("createdAt") <= last_month_end)
            )
            .sum()
            .alias("VideosLastMonth"),
            pl.col("Category").drop_nulls().unique().alias("creator_categories"),
        ]
    )


def _aggregate_creator_embeddings(video_embeddings: pl.DataFrame) -> pl.DataFrame:
    if video_embeddings.is_empty():
        return pl.DataFrame(schema={"CreatorID": pl.Utf8, "creator_embedding": pl.Array(pl.Float32, 384)})

    dimension = len(video_embeddings.select("video_embedding").to_series().to_list()[0])
    vector_exprs = [pl.col("video_embedding").arr.get(i).alias(f"v_{i}") for i in range(dimension)]
    mean_exprs = [pl.col(f"v_{i}").mean().alias(f"v_{i}") for i in range(dimension)]

    return (
        ensure_datetime(video_embeddings, "createdAt")
        .sort("createdAt", descending=True)
        .group_by("CreatorID")
        .head(MAX_HISTORY_VIDEOS)
        .with_columns(vector_exprs)
        .group_by("CreatorID")
        .agg(mean_exprs)
        .with_columns(
            pl.concat_list([f"v_{i}" for i in range(dimension)])
            .cast(pl.Array(pl.Float32, dimension))
            .alias("creator_embedding")
        )
        .select(["CreatorID", "creator_embedding"])
    )


def run(settings: AppSettings | None = None) -> dict[str, object]:
    resolved = settings or get_settings()
    store = ObjectStore(resolved)
    repository = SourceRepository(resolved)
    manifest = latest_or_default_feature_manifest(store)

    video_embeddings = store.load_parquet(resolved.video_embeddings_key)
    video_rows = repository.fetch_all_video_rows()
    video_stats = _aggregate_video_stats(video_rows)
    creator_embeddings = _aggregate_creator_embeddings(video_embeddings)
    creator_ids = creator_embeddings["CreatorID"].to_list()
    profiles = _profile_frame(repository.fetch_profiles(creator_ids))

    merged = video_stats.join(creator_embeddings, on="CreatorID", how="inner")
    merged = merged.join(profiles, on="CreatorID", how="left")
    merged = merged.with_columns(
        [
            pl.col("FollowersCount").fill_null(0),
            pl.col("IsVerified").fill_null(False),
            pl.col("IsPlusVerified").fill_null(False),
            pl.col("AccountStatus").fill_null("unknown"),
            pl.col("AllowFollowing").fill_null(True),
            pl.col("Name").fill_null("Unknown"),
            pl.col("UserName").fill_null(""),
            pl.col("ProfileImageURL").fill_null(""),
            pl.col("Location").fill_null(""),
            pl.col("Region").fill_null(""),
            pl.col("Continent").fill_null(""),
        ]
    )
    merged = merged.with_columns(
        [
            pl.col("Location").map_elements(stable_bucket, return_dtype=pl.Float64).alias("location_bucket"),
            pl.col("Region").map_elements(stable_bucket, return_dtype=pl.Float64).alias("region_bucket"),
            pl.col("createdAt")
            .cast(pl.Datetime, strict=False)
            .alias("createdAt"),
            pl.col("last_upload_ts").cast(pl.Datetime, strict=False).alias("last_upload_ts"),
        ]
    )

    store.save_parquet(merged.sort("total_views", descending=True), resolved.creator_store_key)
    manifest["creator_store_rows"] = len(merged)
    manifest["creator_store_updated_at"] = datetime.now(timezone.utc).isoformat()
    store.save_json(manifest, resolved.feature_manifest_key)

    return {
        "status": "success",
        "creator_rows": len(merged),
        "embedding_dimension": int(np.array(merged["creator_embedding"][0]).shape[0]) if len(merged) else 0,
    }

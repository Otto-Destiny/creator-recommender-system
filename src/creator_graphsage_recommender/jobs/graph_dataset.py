"""Graph dataset builder for GraphSAGE training."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations

import numpy as np
import polars as pl

from creator_graphsage_recommender.core.feature_engineering import (
    ensure_datetime,
    recency_weight,
    stable_bucket,
    weighted_average,
)
from creator_graphsage_recommender.core.logging_utils import get_logger
from creator_graphsage_recommender.core.repository import SourceRepository
from creator_graphsage_recommender.core.settings import AppSettings, get_settings
from creator_graphsage_recommender.core.storage import ObjectStore, latest_or_default_feature_manifest

LOGGER = get_logger(__name__)
MAX_RECENT_EVENTS = 50
MAX_COAUDIENCE_NEIGHBORS = 15


def _normalize_interactions(rows: list[dict[str, object]]) -> pl.DataFrame:
    cleaned = []
    for row in rows:
        creator_id = row.get("creatorId") or row.get("CreatorID")
        if not creator_id:
            continue
        cleaned.append(
            {
                "ViewerID": str(row.get("UserID", "")),
                "CreatorID": str(creator_id),
                "eventValue": float(row.get("eventValue") or 1.0),
                "createdAt": row.get("createdAt"),
            }
        )
    frame = pl.DataFrame(cleaned)
    frame = ensure_datetime(frame, "createdAt")
    return frame.sort(["ViewerID", "createdAt"], descending=[False, True]).group_by("ViewerID").head(MAX_RECENT_EVENTS)


def _normalize_follows(rows: list[dict[str, object]]) -> pl.DataFrame:
    frame = pl.DataFrame(
        {
            "ViewerID": [str(row.get("FollowerID", "")) for row in rows],
            "CreatorID": [str(row.get("UserID", "")) for row in rows],
            "createdAt": [row.get("createdAt") for row in rows],
        }
    )
    return ensure_datetime(frame, "createdAt")


def _viewer_store(interactions: pl.DataFrame, creator_store: pl.DataFrame, profiles: pl.DataFrame) -> pl.DataFrame:
    creator_lookup = {}
    creator_categories = {}
    for row in creator_store.select(["CreatorID", "creator_embedding", "creator_categories"]).iter_rows(named=True):
        creator_lookup[row["CreatorID"]] = np.array(row["creator_embedding"], dtype=np.float32)
        creator_categories[row["CreatorID"]] = row.get("creator_categories") or []

    grouped: list[dict[str, object]] = []
    for viewer_id, block in interactions.partition_by("ViewerID", as_dict=True).items():
        vectors = []
        weights = []
        categories: list[str] = []
        latest_activity = None
        for row in block.iter_rows(named=True):
            creator_id = row["CreatorID"]
            if creator_id not in creator_lookup:
                continue
            vectors.append(creator_lookup[creator_id])
            weights.append(float(row["eventValue"]) * recency_weight(row["createdAt"], 30.0))
            categories.extend(creator_categories.get(creator_id, []))
            latest_activity = row["createdAt"] if latest_activity is None else max(latest_activity, row["createdAt"])
        if not vectors:
            continue
        grouped.append(
            {
                "ViewerID": viewer_id,
                "viewer_embedding": weighted_average(vectors, weights),
                "last_active_ts": latest_activity,
                "watched_categories": list(dict.fromkeys(categories)),
            }
        )

    frame = pl.DataFrame(grouped)
    frame = ensure_datetime(frame, "last_active_ts")
    profiles = profiles.rename({"CreatorID": "ViewerID"})
    frame = frame.join(
        profiles.select(
            [
                "ViewerID",
                "FollowersCount",
                "Location",
                "Region",
                "IsVerified",
                "IsPlusVerified",
                "AccountStatus",
                "AllowFollowing",
            ]
        ),
        on="ViewerID",
        how="left",
    )
    return frame.with_columns(
        [
            pl.col("FollowersCount").fill_null(0),
            pl.col("Location").fill_null(""),
            pl.col("Region").fill_null(""),
            pl.col("IsVerified").fill_null(False),
            pl.col("IsPlusVerified").fill_null(False),
            pl.col("AccountStatus").fill_null("unknown"),
            pl.col("AllowFollowing").fill_null(True),
            pl.col("Location").map_elements(stable_bucket, return_dtype=pl.Float64).alias("location_bucket"),
            pl.col("Region").map_elements(stable_bucket, return_dtype=pl.Float64).alias("region_bucket"),
        ]
    )


def _coaudience_edges(interactions: pl.DataFrame) -> pl.DataFrame:
    creator_pairs = Counter()
    creator_neighbor_scores: dict[str, Counter[str]] = defaultdict(Counter)

    viewer_to_creators = interactions.group_by("ViewerID").agg(pl.col("CreatorID").unique()).to_dicts()
    for row in viewer_to_creators:
        creator_ids = sorted(row["CreatorID"])
        for first_id, second_id in combinations(creator_ids, 2):
            creator_pairs[(first_id, second_id)] += 1
            creator_neighbor_scores[first_id][second_id] += 1
            creator_neighbor_scores[second_id][first_id] += 1

    rows = []
    for source_id, neighbors in creator_neighbor_scores.items():
        for target_id, weight in neighbors.most_common(MAX_COAUDIENCE_NEIGHBORS):
            rows.append(
                {
                    "source_id": source_id,
                    "target_id": target_id,
                    "edge_type": "coaudience",
                    "weight": float(weight),
                    "createdAt": None,
                }
            )

    return pl.DataFrame(rows)


def _engagement_edges(interactions: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for row in interactions.iter_rows(named=True):
        rows.append(
            {
                "source_id": row["ViewerID"],
                "target_id": row["CreatorID"],
                "edge_type": "engaged",
                "weight": float(row["eventValue"]) * recency_weight(row["createdAt"], 30.0),
                "createdAt": row["createdAt"],
            }
        )
    return pl.DataFrame(rows)


def _follow_edges(follows: pl.DataFrame) -> pl.DataFrame:
    return follows.rename({"ViewerID": "source_id", "CreatorID": "target_id"}).with_columns(
        [pl.lit("follow").alias("edge_type"), pl.lit(1.0).alias("weight")]
    )


def run(settings: AppSettings | None = None) -> dict[str, object]:
    resolved = settings or get_settings()
    store = ObjectStore(resolved)
    repository = SourceRepository(resolved)
    manifest = latest_or_default_feature_manifest(store)

    creator_store = store.load_parquet(resolved.creator_store_key)
    profiles = creator_store.select(
        [
            "CreatorID",
            "FollowersCount",
            "Location",
            "Region",
            "IsVerified",
            "IsPlusVerified",
            "AccountStatus",
            "AllowFollowing",
        ]
    ).unique(subset=["CreatorID"])

    interactions = _normalize_interactions(repository.fetch_watch_events(180))
    follows = _normalize_follows(repository.fetch_follow_edges())
    viewers = _viewer_store(interactions, creator_store, profiles)

    edges = pl.concat(
        [
            _engagement_edges(interactions),
            _follow_edges(follows),
            _coaudience_edges(interactions),
        ],
        how="vertical",
    )
    edges = ensure_datetime(edges, "createdAt")

    store.save_parquet(viewers, resolved.viewer_store_key)
    store.save_parquet(edges, resolved.graph_edges_key)

    manifest["viewer_store_rows"] = len(viewers)
    manifest["graph_edge_rows"] = len(edges)
    manifest["graph_dataset_updated_at"] = datetime.now(timezone.utc).isoformat()
    store.save_json(manifest, resolved.feature_manifest_key)

    return {
        "status": "success",
        "viewer_rows": len(viewers),
        "edge_rows": len(edges),
    }

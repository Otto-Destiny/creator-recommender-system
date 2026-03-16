"""Publish feature stores and graph edges into Neo4j."""

from __future__ import annotations

from datetime import datetime, timezone
import math

import polars as pl

from creator_graphsage_recommender.core.logging_utils import get_logger
from creator_graphsage_recommender.core.neo4j import run_write_query
from creator_graphsage_recommender.core.settings import AppSettings, get_settings
from creator_graphsage_recommender.core.storage import ObjectStore, latest_or_default_feature_manifest

LOGGER = get_logger(__name__)

CREATOR_NODE_FIELDS = [
    "Name",
    "UserName",
    "ProfileImageURL",
    "Location",
    "Region",
    "Continent",
    "FollowersCount",
    "IsVerified",
    "IsPlusVerified",
    "AccountStatus",
    "AllowFollowing",
    "total_views",
    "TotalVideoCount",
    "VideosLast3Days",
    "VideosThisMonth",
    "VideosLastMonth",
    "location_bucket",
    "region_bucket",
    "createdAt",
    "LastActiveTime",
    "last_upload_ts",
]
VIEWER_NODE_FIELDS = [
    "FollowersCount",
    "Location",
    "Region",
    "IsVerified",
    "IsPlusVerified",
    "AccountStatus",
    "AllowFollowing",
    "location_bucket",
    "region_bucket",
    "last_active_ts",
]

CREATE_CONSTRAINTS = [
    "CREATE CONSTRAINT viewer_id_unique IF NOT EXISTS FOR (node:Viewer) REQUIRE node.ViewerID IS UNIQUE",
    "CREATE CONSTRAINT creator_id_unique IF NOT EXISTS FOR (node:Creator) REQUIRE node.CreatorID IS UNIQUE",
    "CREATE INDEX creator_status_index IF NOT EXISTS FOR (node:Creator) ON (node.AccountStatus, node.AllowFollowing)",
]

UPSERT_VIEWERS = """
UNWIND $rows AS row
MERGE (node:Viewer {ViewerID: row.ViewerID})
SET node += row.props
"""

UPSERT_CREATORS = """
UNWIND $rows AS row
MERGE (node:Creator {CreatorID: row.CreatorID})
SET node += row.props
"""

UPSERT_ENGAGED = """
UNWIND $rows AS row
MATCH (viewer:Viewer {ViewerID: row.source_id})
MATCH (creator:Creator {CreatorID: row.target_id})
MERGE (viewer)-[rel:ENGAGED]->(creator)
SET rel.weight = row.weight,
    rel.createdAt = row.createdAt,
    rel.syncVersion = row.syncVersion
"""

UPSERT_FOLLOW = """
UNWIND $rows AS row
MATCH (viewer:Viewer {ViewerID: row.source_id})
MATCH (creator:Creator {CreatorID: row.target_id})
MERGE (viewer)-[rel:FOLLOW]->(creator)
SET rel.weight = row.weight,
    rel.createdAt = row.createdAt,
    rel.syncVersion = row.syncVersion
"""

UPSERT_COAUDIENCE = """
UNWIND $rows AS row
MATCH (source:Creator {CreatorID: row.source_id})
MATCH (target:Creator {CreatorID: row.target_id})
MERGE (source)-[rel:COAUDIENCE]->(target)
SET rel.weight = row.weight,
    rel.createdAt = row.createdAt,
    rel.syncVersion = row.syncVersion
"""

CLEANUP_RELATIONSHIPS = [
    "MATCH ()-[rel:ENGAGED]->() WHERE coalesce(rel.syncVersion, '') <> $sync_version DELETE rel",
    "MATCH ()-[rel:FOLLOW]->() WHERE coalesce(rel.syncVersion, '') <> $sync_version DELETE rel",
    "MATCH ()-[rel:COAUDIENCE]->() WHERE coalesce(rel.syncVersion, '') <> $sync_version DELETE rel",
]

CLEANUP_NODES = [
    "MATCH (node:Viewer) WHERE coalesce(node.syncVersion, '') <> $sync_version DETACH DELETE node",
    "MATCH (node:Creator) WHERE coalesce(node.syncVersion, '') <> $sync_version DETACH DELETE node",
]


def _clean_value(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, list):
        cleaned_items = []
        for item in value:
            cleaned = _clean_value(item)
            if cleaned is not None:
                cleaned_items.append(cleaned)
        return cleaned_items
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _batched(rows: list[dict[str, object]], batch_size: int):
    for index in range(0, len(rows), batch_size):
        yield rows[index : index + batch_size]


def build_node_rows(
    frame: pl.DataFrame,
    id_column: str,
    field_names: list[str],
    sync_version: str,
) -> list[dict[str, object]]:
    """Convert a feature store frame into Neo4j node payloads."""
    available = [field for field in field_names if field in frame.columns]
    rows = []
    for row in frame.select([id_column, *available]).iter_rows(named=True):
        identifier = str(row.get(id_column) or "")
        if not identifier:
            continue
        props = {"syncVersion": sync_version}
        for field in available:
            cleaned = _clean_value(row.get(field))
            if cleaned is not None:
                props[field] = cleaned
        rows.append({id_column: identifier, "props": props})
    return rows


def aggregate_relationship_rows(
    edges: pl.DataFrame,
    edge_type: str,
    sync_version: str,
) -> list[dict[str, object]]:
    """Collapse edge events into one payload row per relationship."""
    filtered = edges.filter(pl.col("edge_type") == edge_type)
    if filtered.is_empty():
        return []

    aggregated = filtered.group_by(["source_id", "target_id"]).agg(
        [
            pl.col("weight").sum().alias("weight"),
            pl.col("createdAt").max().alias("createdAt"),
        ]
    )
    rows = []
    for row in aggregated.iter_rows(named=True):
        source_id = str(row.get("source_id") or "")
        target_id = str(row.get("target_id") or "")
        if not source_id or not target_id:
            continue
        rows.append(
            {
                "source_id": source_id,
                "target_id": target_id,
                "weight": float(row.get("weight") or 0.0),
                "createdAt": _clean_value(row.get("createdAt")),
                "syncVersion": sync_version,
            }
        )
    return rows


def _write_batches(statement: str, rows: list[dict[str, object]], settings: AppSettings) -> None:
    for batch in _batched(rows, settings.neo4j_sync_batch_size):
        run_write_query(statement, {"rows": batch}, settings=settings)


def run(settings: AppSettings | None = None) -> dict[str, object]:
    resolved = settings or get_settings()
    if not resolved.neo4j_enabled:
        return {"status": "skipped", "reason": "neo4j_disabled"}

    store = ObjectStore(resolved)
    manifest = latest_or_default_feature_manifest(store)
    viewers = store.load_parquet(resolved.viewer_store_key)
    creators = store.load_parquet(resolved.creator_store_key)
    edges = store.load_parquet(resolved.graph_edges_key)
    sync_version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    for statement in CREATE_CONSTRAINTS:
        run_write_query(statement, settings=resolved)

    viewer_rows = build_node_rows(viewers, "ViewerID", VIEWER_NODE_FIELDS, sync_version)
    creator_rows = build_node_rows(creators, "CreatorID", CREATOR_NODE_FIELDS, sync_version)
    engaged_rows = aggregate_relationship_rows(edges, "engaged", sync_version)
    follow_rows = aggregate_relationship_rows(edges, "follow", sync_version)
    coaudience_rows = aggregate_relationship_rows(edges, "coaudience", sync_version)

    _write_batches(UPSERT_VIEWERS, viewer_rows, resolved)
    _write_batches(UPSERT_CREATORS, creator_rows, resolved)
    _write_batches(UPSERT_ENGAGED, engaged_rows, resolved)
    _write_batches(UPSERT_FOLLOW, follow_rows, resolved)
    _write_batches(UPSERT_COAUDIENCE, coaudience_rows, resolved)

    for statement in CLEANUP_RELATIONSHIPS:
        run_write_query(statement, {"sync_version": sync_version}, settings=resolved)
    for statement in CLEANUP_NODES:
        run_write_query(statement, {"sync_version": sync_version}, settings=resolved)

    manifest["neo4j_sync_version"] = sync_version
    manifest["neo4j_sync_updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest["neo4j_viewer_rows"] = len(viewer_rows)
    manifest["neo4j_creator_rows"] = len(creator_rows)
    manifest["neo4j_edge_rows"] = len(engaged_rows) + len(follow_rows) + len(coaudience_rows)
    store.save_json(manifest, resolved.feature_manifest_key)

    LOGGER.info(
        "Neo4j sync complete viewers=%s creators=%s edges=%s",
        len(viewer_rows),
        len(creator_rows),
        len(engaged_rows) + len(follow_rows) + len(coaudience_rows),
    )
    return {
        "status": "success",
        "sync_version": sync_version,
        "viewer_rows": len(viewer_rows),
        "creator_rows": len(creator_rows),
        "edge_rows": len(engaged_rows) + len(follow_rows) + len(coaudience_rows),
    }

"""Neo4j graph repository for candidate generation."""

from __future__ import annotations

from creator_graphsage_recommender.core.logging_utils import get_logger
from creator_graphsage_recommender.core.neo4j import run_read_query
from creator_graphsage_recommender.core.settings import AppSettings, get_settings

LOGGER = get_logger(__name__)

CANDIDATE_QUERY = """
MATCH (viewer:Viewer {ViewerID: $viewer_id})
WITH viewer, $excluded_ids AS excluded_ids
CALL {
  WITH viewer, excluded_ids
  MATCH (viewer)-[:FOLLOW|ENGAGED]->(anchor:Creator)<-[:FOLLOW|ENGAGED]-(peer:Viewer)-[:FOLLOW|ENGAGED]->(candidate:Creator)
  WHERE peer.ViewerID <> viewer.ViewerID
    AND NOT candidate.CreatorID IN excluded_ids
    AND coalesce(candidate.AllowFollowing, true) = true
    AND coalesce(candidate.AccountStatus, 'unknown') = 'active'
  WITH candidate, count(DISTINCT peer) AS peer_overlap, count(DISTINCT anchor) AS anchor_overlap
  RETURN
    candidate.CreatorID AS creator_id,
    (peer_overlap * 3.0) + anchor_overlap AS neo4j_score,
    peer_overlap AS peer_overlap,
    anchor_overlap AS anchor_overlap,
    'peer_overlap' AS reason
  UNION
  WITH viewer, excluded_ids
  MATCH (viewer)-[:FOLLOW|ENGAGED]->(anchor:Creator)-[bridge:COAUDIENCE]->(candidate:Creator)
  WHERE NOT candidate.CreatorID IN excluded_ids
    AND coalesce(candidate.AllowFollowing, true) = true
    AND coalesce(candidate.AccountStatus, 'unknown') = 'active'
  WITH candidate, sum(coalesce(bridge.weight, 1.0)) AS bridge_weight, count(DISTINCT anchor) AS anchor_overlap
  RETURN
    candidate.CreatorID AS creator_id,
    bridge_weight + anchor_overlap AS neo4j_score,
    toInteger(round(bridge_weight)) AS peer_overlap,
    anchor_overlap AS anchor_overlap,
    'coaudience' AS reason
}
WITH creator_id,
     sum(neo4j_score) AS neo4j_score,
     max(peer_overlap) AS peer_overlap,
     max(anchor_overlap) AS anchor_overlap,
     collect(reason) AS reasons
RETURN creator_id, neo4j_score, peer_overlap, anchor_overlap, reasons[0] AS reason
ORDER BY neo4j_score DESC
LIMIT $limit
"""


def normalize_candidate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Normalize raw candidate rows into a compact score map."""
    cleaned = []
    for row in rows:
        creator_id = str(row.get("creator_id") or "")
        if not creator_id:
            continue
        cleaned.append(
            {
                "creator_id": creator_id,
                "neo4j_score": max(0.0, float(row.get("neo4j_score") or 0.0)),
                "peer_overlap": int(row.get("peer_overlap") or 0),
                "anchor_overlap": int(row.get("anchor_overlap") or 0),
                "reason": row.get("reason") or "neo4j",
            }
        )
    if not cleaned:
        return []

    max_score = max(item["neo4j_score"] for item in cleaned)
    for item in cleaned:
        item["candidate_score"] = (item["neo4j_score"] / max_score) if max_score > 0 else 0.0
    return cleaned


class Neo4jGraphRepository:
    """Read candidate creators from the Neo4j graph backend."""

    def __init__(self, settings: AppSettings | None = None):
        self.settings = settings or get_settings()

    def fetch_candidate_creators(
        self,
        viewer_id: str,
        excluded_ids: set[str],
        limit: int | None = None,
    ) -> list[dict[str, object]]:
        if not self.settings.neo4j_enabled:
            return []
        try:
            rows = run_read_query(
                CANDIDATE_QUERY,
                {
                    "viewer_id": viewer_id,
                    "excluded_ids": sorted(excluded_ids),
                    "limit": max(1, limit or self.settings.neo4j_max_candidates),
                },
                settings=self.settings,
            )
            return normalize_candidate_rows(rows)
        except Exception as exc:  # pragma: no cover - depends on runtime services
            LOGGER.warning("Neo4j candidate query failed: %s", exc)
            return []

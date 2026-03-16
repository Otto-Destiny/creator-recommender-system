import pytest

pl = pytest.importorskip("polars")

from creator_graphsage_recommender.core.neo4j_graph import normalize_candidate_rows
from creator_graphsage_recommender.jobs.neo4j_sync import aggregate_relationship_rows


def test_normalize_candidate_rows_scales_to_top_score():
    rows = normalize_candidate_rows(
        [
            {"creator_id": "c1", "neo4j_score": 8.0, "peer_overlap": 2, "anchor_overlap": 1},
            {"creator_id": "c2", "neo4j_score": 4.0, "peer_overlap": 1, "anchor_overlap": 1},
        ]
    )
    assert rows[0]["candidate_score"] == 1.0
    assert rows[1]["candidate_score"] == 0.5


def test_aggregate_relationship_rows_collapses_duplicates():
    edges = pl.DataFrame(
        {
            "source_id": ["viewer-a", "viewer-a", "viewer-a"],
            "target_id": ["creator-a", "creator-a", "creator-b"],
            "edge_type": ["engaged", "engaged", "engaged"],
            "weight": [1.5, 2.5, 1.0],
            "createdAt": [None, None, None],
        }
    )

    rows = aggregate_relationship_rows(edges, "engaged", "sync-1")
    lookup = {(row["source_id"], row["target_id"]): row for row in rows}

    assert len(rows) == 2
    assert lookup[("viewer-a", "creator-a")]["weight"] == 4.0
    assert lookup[("viewer-a", "creator-a")]["syncVersion"] == "sync-1"

"""Recommendation service orchestration."""

from __future__ import annotations

import numpy as np
import polars as pl
import torch

from creator_graphsage_recommender.core.cache import get_json, get_redis_client, set_json
from creator_graphsage_recommender.core.feature_engineering import recency_weight, score_to_api, weighted_average
from creator_graphsage_recommender.core.neo4j import get_neo4j_status
from creator_graphsage_recommender.core.repository import SourceRepository
from creator_graphsage_recommender.core.settings import AppSettings, get_settings
from creator_graphsage_recommender.core.types import RecommendationRecord
from creator_graphsage_recommender.inference.artifacts import ArtifactRegistry
from creator_graphsage_recommender.inference.fallback import FallbackRanker


class RecommendationService:
    """Serve creator recommendations from GraphSAGE artifacts."""

    def __init__(self, settings: AppSettings | None = None):
        self.settings = settings or get_settings()
        self.repository = SourceRepository(self.settings)
        self.registry = ArtifactRegistry(self.settings)

    def health(self) -> dict[str, object]:
        artifacts = self.registry.loaded
        redis_client = get_redis_client(self.settings)
        return {
            "status": "healthy",
            "artifact_version": artifacts.version,
            "artifact_loaded_at": artifacts.loaded_at,
            "creator_count": int(len(artifacts.creator_store)),
            "neo4j": get_neo4j_status(self.settings),
            "redis": "connected" if redis_client else "disabled",
        }

    def recommend(self, user_id: str, limit: int) -> dict[str, object]:
        limit = max(1, min(limit, self.settings.max_recommendations))
        artifacts = self.registry.refresh(force=False)
        cache_key = f"recommendation:{user_id}:{artifacts.version}:{limit}"
        cached = get_json(cache_key, self.settings)
        if cached:
            return cached

        user_profile = self.repository.fetch_user_profile(user_id) or {}
        blocked_ids = self.repository.fetch_blocked_ids(user_id)
        blocked_ids |= self.repository.fetch_user_followees(user_id)

        neo4j_candidates = self.repository.fetch_neo4j_candidate_creators(
            user_id,
            blocked_ids,
            self.settings.neo4j_max_candidates,
        )
        recommendations = self._graphsage_rank(
            user_id,
            limit,
            blocked_ids,
            candidate_rows=neo4j_candidates,
        )
        seen_ids = {item["UserID"] for item in recommendations}

        if len(recommendations) < limit:
            recommendations.extend(
                self._graphsage_rank(
                    user_id,
                    limit - len(recommendations),
                    blocked_ids,
                    seen_ids=seen_ids,
                )
            )
            seen_ids = {item["UserID"] for item in recommendations}

        if len(recommendations) < limit:
            fallback = FallbackRanker(artifacts.creator_store)
            needed = limit - len(recommendations)
            for row in fallback.recommend(user_profile, blocked_ids, needed, seen_ids):
                recommendations.append(
                    RecommendationRecord(
                        user_id=row["CreatorID"],
                        name=row.get("Name") or row.get("UserName") or "Unknown",
                        allow_following=bool(row.get("AllowFollowing", True)),
                        username=row.get("UserName") or "",
                        profile_image_url=row.get("ProfileImageURL") or "",
                        plus_verified=bool(row.get("IsPlusVerified", False)),
                        verified=bool(row.get("IsVerified", False)),
                        followers_count=int(row.get("FollowersCount") or 0),
                        score=score_to_api(0.4),
                        source="fallback",
                    ).to_api_dict()
                )
                seen_ids.add(row["CreatorID"])
                if len(recommendations) >= limit:
                    break

        response = {"user": user_id, "recommendations": recommendations[:limit]}
        set_json(cache_key, response, ttl_seconds=self.settings.cache_ttl_seconds, settings=self.settings)
        return response

    def _graphsage_rank(
        self,
        user_id: str,
        limit: int,
        blocked_ids: set[str],
        candidate_rows: list[dict[str, object]] | None = None,
        seen_ids: set[str] | None = None,
    ) -> list[dict[str, object]]:
        artifacts = self.registry.loaded
        viewer_embedding = self._viewer_embedding(user_id, artifacts)
        if viewer_embedding is None:
            return []

        excluded_ids = blocked_ids | (seen_ids or set())
        candidate_frame = artifacts.creator_store.filter(
            (pl.col("AllowFollowing") == True)
            & (pl.col("AccountStatus") == "active")
            & (~pl.col("CreatorID").is_in(list(excluded_ids)))
        )
        source_name = "graphsage"
        candidate_signal = {}
        if candidate_rows:
            candidate_ids = [row["creator_id"] for row in candidate_rows if row.get("creator_id")]
            if candidate_ids:
                candidate_frame = candidate_frame.filter(pl.col("CreatorID").is_in(candidate_ids))
                candidate_signal = {
                    row["creator_id"]: float(row.get("candidate_score") or 0.0)
                    for row in candidate_rows
                    if row.get("creator_id")
                }
                source_name = "graphsage_neo4j"
        if candidate_frame.is_empty():
            return []

        candidate_rows = [row for row in candidate_frame.iter_rows(named=True) if row["CreatorID"] in artifacts.creator_index]
        if not candidate_rows:
            return []

        creator_indices = [artifacts.creator_index[row["CreatorID"]] for row in candidate_rows]
        creator_embeddings = torch.tensor(artifacts.creator_matrix[creator_indices], dtype=torch.float32)
        viewer_tensor = torch.tensor(
            np.repeat(viewer_embedding[None, :], len(creator_indices), axis=0),
            dtype=torch.float32,
        )

        with torch.no_grad():
            scores = torch.sigmoid(artifacts.model.score_pairs(viewer_tensor, creator_embeddings)).numpy()

        ranking = []
        for row, probability in zip(candidate_rows, scores):
            blended_probability = float(probability)
            if candidate_signal:
                blended_probability = min(
                    1.0,
                    (blended_probability * 0.9) + (candidate_signal.get(row["CreatorID"], 0.0) * 0.1),
                )
            ranking.append(
                RecommendationRecord(
                    user_id=row["CreatorID"],
                    name=row.get("Name") or row.get("UserName") or "Unknown",
                    allow_following=bool(row.get("AllowFollowing", True)),
                    username=row.get("UserName") or "",
                    profile_image_url=row.get("ProfileImageURL") or "",
                    plus_verified=bool(row.get("IsPlusVerified", False)),
                    verified=bool(row.get("IsVerified", False)),
                    followers_count=int(row.get("FollowersCount") or 0),
                    score=score_to_api(blended_probability),
                    source=source_name,
                ).to_api_dict()
            )
        ranking.sort(key=lambda item: item["score"], reverse=True)
        return ranking[:limit]

    def _viewer_embedding(self, user_id: str, artifacts) -> np.ndarray | None:
        if user_id in artifacts.viewer_index:
            index = artifacts.viewer_index[user_id]
            return np.array(artifacts.viewer_embeddings["graph_embedding"][index], dtype=np.float32)

        recent = self.repository.fetch_recent_high_value_creators(user_id, self.settings.watch_history_limit)
        vectors = []
        weights = []
        for row in recent:
            creator_id = str(row.get("creatorId") or "")
            if creator_id not in artifacts.creator_index:
                continue
            creator_index = artifacts.creator_index[creator_id]
            vectors.append(artifacts.creator_matrix[creator_index])
            weights.append(float(row.get("eventValue") or 1.0) * recency_weight(row.get("createdAt")))
        if not vectors:
            return None
        return weighted_average(vectors, weights)

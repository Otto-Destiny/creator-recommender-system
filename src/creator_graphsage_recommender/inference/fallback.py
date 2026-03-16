"""Fallback ranking for low-signal users."""

from __future__ import annotations

import polars as pl


class FallbackRanker:
    """Deterministic fallback over the creator feature store."""

    def __init__(self, creator_store: pl.DataFrame):
        self.creator_store = creator_store

    def recommend(
        self,
        user_profile: dict[str, object] | None,
        blocked_ids: set[str],
        limit: int,
        seen_ids: set[str] | None = None,
    ) -> list[dict[str, object]]:
        seen_ids = seen_ids or set()
        candidates = self.creator_store.filter(
            (pl.col("AllowFollowing") == True)
            & (pl.col("AccountStatus") == "active")
            & (~pl.col("CreatorID").is_in(list(blocked_ids | seen_ids)))
        )

        location = ""
        if user_profile:
            location = user_profile.get("Location") or user_profile.get("Country") or ""

        base_order = ["IsPlusVerified", "IsVerified", "total_views"]
        if location:
            local = candidates.filter(pl.col("Location") == location).sort(base_order, descending=[True, True, True])
            global_pool = candidates.sort(base_order, descending=[True, True, True])
            candidates = pl.concat([local, global_pool], how="vertical").unique(subset=["CreatorID"], keep="first")
        else:
            candidates = candidates.sort(base_order, descending=[True, True, True])
        return candidates.head(limit).to_dicts()

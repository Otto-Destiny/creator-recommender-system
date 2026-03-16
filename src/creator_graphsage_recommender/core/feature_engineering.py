"""Reusable feature transforms shared by jobs, training, and inference."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib

import numpy as np

try:
    import polars as pl
except ImportError:  # pragma: no cover
    pl = None


def stable_bucket(value: object, scale: int = 1024) -> float:
    """Encode text into a stable numeric bucket in [0, 1]."""
    text = str(value or "").strip().lower()
    if not text:
        return 0.0
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return (int(digest[:8], 16) % scale) / float(scale)


def ensure_datetime(frame: pl.DataFrame, column_name: str) -> pl.DataFrame:
    """Cast a mixed column into a Polars datetime column."""
    if pl is None:
        raise RuntimeError("polars is required for dataframe transforms")
    if column_name not in frame.columns:
        return frame
    return frame.with_columns(
        pl.coalesce(
            [
                pl.col(column_name).cast(pl.Datetime, strict=False),
                pl.col(column_name).str.to_datetime(strict=False),
                pl.from_epoch(pl.col(column_name).cast(pl.Int64, strict=False), time_unit="s"),
            ]
        ).alias(column_name)
    )


def weighted_average(vectors: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Return a safe weighted mean for a list of vectors."""
    if not vectors:
        return np.zeros(0, dtype=np.float32)
    matrix = np.vstack(vectors).astype(np.float32)
    weight_array = np.array(weights, dtype=np.float32)
    weight_sum = float(weight_array.sum())
    if weight_sum <= 0:
        return matrix.mean(axis=0)
    return np.average(matrix, axis=0, weights=weight_array).astype(np.float32)


def timestamp_seconds(value: object) -> float:
    """Normalize datetime-like values into seconds."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return float(value.timestamp())
    return 0.0


def recency_weight(created_at: object, half_life_days: float = 30.0) -> float:
    """Compute an exponential decay weight."""
    created_at_seconds = timestamp_seconds(created_at)
    if created_at_seconds <= 0:
        return 1.0
    age_days = max(0.0, (datetime.now(timezone.utc).timestamp() - created_at_seconds) / 86400.0)
    decay_constant = np.log(2.0) / half_life_days
    return float(np.exp(-decay_constant * age_days))


def score_to_api(probability: float) -> int:
    """Convert a model probability to the API score scale."""
    clipped = min(max(float(probability), 0.0), 1.0)
    return int(round(clipped * 10000))


def vector_to_fixed_array(series_name: str, dimension: int) -> pl.Expr:
    """Return a cast expression for a list column."""
    if pl is None:
        raise RuntimeError("polars is required for dataframe transforms")
    return pl.col(series_name).cast(pl.Array(pl.Float32, dimension))

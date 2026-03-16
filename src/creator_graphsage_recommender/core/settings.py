"""Environment-backed settings."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


def _int_env(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def _float_env(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return float(value)


def _csv_ints(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    raw = os.environ.get(name, "")
    if not raw:
        return default
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


@dataclass(frozen=True)
class AppSettings:
    app_name: str = os.environ.get("APP_NAME", "creator-graphsage-recommender")
    environment: str = os.environ.get("ENVIRONMENT", "dev")
    aws_region: str = os.environ.get("AWS_REGION", "")
    model_bucket_name: str = os.environ.get("MODEL_BUCKET_NAME", "")
    feature_prefix: str = os.environ.get("FEATURE_PREFIX", "feature_stores")
    model_prefix: str = os.environ.get("MODEL_PREFIX", "models/graphsage")
    mongo_uri: str = os.environ.get("MONGO_URI", "")
    mongo_db_name: str = os.environ.get("MONGO_DB_NAME", "test")
    redis_url: str = os.environ.get("REDIS_URL", "")
    neo4j_uri: str = os.environ.get("NEO4J_URI", "")
    neo4j_user: str = os.environ.get("NEO4J_USER", "")
    neo4j_password: str = os.environ.get("NEO4J_PASSWORD", "")
    neo4j_database: str = os.environ.get("NEO4J_DATABASE", "")
    ingress_host: str = os.environ.get("INGRESS_HOST", "")
    local_state_dir: Path = Path(os.environ.get("LOCAL_STATE_DIR", ".local-state"))
    local_artifact_dir: str = os.environ.get("LOCAL_ARTIFACT_DIR", "")
    artifact_refresh_interval: int = _int_env("ARTIFACT_REFRESH_INTERVAL", 300)
    cache_ttl_seconds: int = _int_env("CACHE_TTL_SECONDS", 900)
    default_limit: int = _int_env("DEFAULT_LIMIT", 20)
    max_recommendations: int = _int_env("MAX_RECOMMENDATIONS", 100)
    watch_history_limit: int = _int_env("WATCH_HISTORY_LIMIT", 50)
    high_value_event_floor: float = _float_env("HIGH_VALUE_EVENT_FLOOR", 2.0)
    neo4j_max_candidates: int = _int_env("NEO4J_MAX_CANDIDATES", 500)
    neo4j_sync_batch_size: int = _int_env("NEO4J_SYNC_BATCH_SIZE", 500)
    neo4j_pool_size: int = _int_env("NEO4J_POOL_SIZE", 25)
    graph_neighbors: tuple[int, ...] = _csv_ints("GRAPH_NEIGHBORS", (25, 10))
    graph_hidden_dim: int = _int_env("GRAPH_HIDDEN_DIM", 256)
    graph_embed_dim: int = _int_env("GRAPH_EMBED_DIM", 128)
    graph_negative_ratio: int = _int_env("GRAPH_NEGATIVE_RATIO", 4)
    graph_lr: float = _float_env("GRAPH_LR", 0.001)
    graph_weight_decay: float = _float_env("GRAPH_WEIGHT_DECAY", 0.0001)
    graph_dropout: float = _float_env("GRAPH_DROPOUT", 0.1)
    graph_epochs: int = _int_env("GRAPH_EPOCHS", 12)
    graph_batch_size: int = _int_env("GRAPH_BATCH_SIZE", 1024)
    training_positive_window_days: int = _int_env("TRAINING_POSITIVE_WINDOW_DAYS", 7)
    gpu_node_selector_key: str = os.environ.get("GPU_NODE_SELECTOR_KEY", "")
    gpu_node_selector_value: str = os.environ.get("GPU_NODE_SELECTOR_VALUE", "")
    gpu_toleration_key: str = os.environ.get("GPU_TOLERATION_KEY", "")
    gpu_toleration_value: str = os.environ.get("GPU_TOLERATION_VALUE", "")

    @property
    def runtime_cache_dir(self) -> Path:
        return Path(os.environ.get("TMPDIR", "/tmp")) / self.app_name

    @property
    def neo4j_enabled(self) -> bool:
        return bool(self.neo4j_uri)

    @property
    def video_embeddings_key(self) -> str:
        return f"{self.feature_prefix}/video_embeddings.parquet"

    @property
    def creator_store_key(self) -> str:
        return f"{self.feature_prefix}/creator_feature_store_v1.parquet"

    @property
    def viewer_store_key(self) -> str:
        return f"{self.feature_prefix}/viewer_feature_store_v1.parquet"

    @property
    def graph_edges_key(self) -> str:
        return f"{self.feature_prefix}/graph_edges_v1.parquet"

    @property
    def feature_manifest_key(self) -> str:
        return f"{self.feature_prefix}/feature_manifest.json"

    @property
    def latest_manifest_key(self) -> str:
        return f"{self.model_prefix}/latest/artifact_manifest.json"

    def versioned_model_prefix(self, version_tag: str) -> str:
        return f"{self.model_prefix}/{version_tag}"


def get_settings() -> AppSettings:
    """Return a fresh settings object."""
    settings = AppSettings()
    settings.local_state_dir.mkdir(parents=True, exist_ok=True)
    settings.runtime_cache_dir.mkdir(parents=True, exist_ok=True)
    return settings

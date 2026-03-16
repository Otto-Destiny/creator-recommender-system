"""Redis client management."""

from __future__ import annotations

import json
from urllib.parse import urlparse

from creator_graphsage_recommender.core.logging_utils import get_logger
from creator_graphsage_recommender.core.settings import AppSettings, get_settings

try:
    import redis
except ImportError:  # pragma: no cover
    redis = None

LOGGER = get_logger(__name__)
_CLIENT = None


def get_redis_client(settings: AppSettings | None = None):
    """Return a Redis client when configured, else None."""
    global _CLIENT
    resolved = settings or get_settings()
    if not resolved.redis_url:
        return None
    if _CLIENT is not None:
        return _CLIENT
    if redis is None:
        raise RuntimeError("redis is required")

    parsed = urlparse(resolved.redis_url)
    _CLIENT = redis.Redis(
        host=parsed.hostname,
        port=parsed.port or 6379,
        db=int(parsed.path.lstrip("/") or 0),
        password=parsed.password,
        decode_responses=True,
        socket_timeout=5,
        socket_connect_timeout=5,
        retry_on_timeout=True,
        health_check_interval=30,
    )
    _CLIENT.client_info()
    LOGGER.info("Redis connection ready")
    return _CLIENT


def get_json(key: str, settings: AppSettings | None = None) -> dict[str, object] | None:
    client = get_redis_client(settings)
    if client is None:
        return None
    raw = client.get(key)
    return json.loads(raw) if raw else None


def set_json(
    key: str,
    value: dict[str, object],
    ttl_seconds: int | None = None,
    settings: AppSettings | None = None,
) -> None:
    client = get_redis_client(settings)
    if client is None:
        return
    client.set(key, json.dumps(value), ex=ttl_seconds)

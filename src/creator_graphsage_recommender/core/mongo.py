"""Mongo client management."""

from __future__ import annotations

from functools import lru_cache

from creator_graphsage_recommender.core.logging_utils import get_logger
from creator_graphsage_recommender.core.settings import AppSettings, get_settings

try:
    from pymongo import MongoClient
except ImportError:  # pragma: no cover
    MongoClient = None

LOGGER = get_logger(__name__)


@lru_cache(maxsize=1)
def _build_client(uri: str):
    if not uri:
        raise ValueError("MONGO_URI is required")
    if MongoClient is None:
        raise RuntimeError("pymongo is required")

    client = MongoClient(
        uri,
        maxPoolSize=10,
        minPoolSize=1,
        maxIdleTimeMS=60000,
        socketTimeoutMS=45000,
        serverSelectionTimeoutMS=10000,
        retryWrites=True,
        retryReads=True,
    )
    client.admin.command("hello")
    LOGGER.info("Mongo connection ready")
    return client


def get_mongo_client(settings: AppSettings | None = None):
    """Return the cached Mongo client."""
    resolved = settings or get_settings()
    return _build_client(resolved.mongo_uri)


def get_database(settings: AppSettings | None = None):
    """Return the configured Mongo database."""
    resolved = settings or get_settings()
    return get_mongo_client(resolved)[resolved.mongo_db_name]

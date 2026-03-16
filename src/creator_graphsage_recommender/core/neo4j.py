"""Neo4j client helpers shared by jobs and online inference."""

from __future__ import annotations

from functools import lru_cache
import time

from creator_graphsage_recommender.core.logging_utils import get_logger
from creator_graphsage_recommender.core.settings import AppSettings, get_settings

try:
    from neo4j import GraphDatabase
    from neo4j.exceptions import ServiceUnavailable, SessionExpired, TransientError
except ImportError:  # pragma: no cover
    GraphDatabase = None
    ServiceUnavailable = SessionExpired = TransientError = Exception

LOGGER = get_logger(__name__)
TRANSIENT_ERRORS = (ServiceUnavailable, SessionExpired, TransientError)


def _session_kwargs(settings: AppSettings) -> dict[str, object]:
    return {"database": settings.neo4j_database} if settings.neo4j_database else {}


@lru_cache(maxsize=1)
def _build_driver(uri: str, user: str, password: str, database: str, pool_size: int):
    if not uri:
        return None
    if GraphDatabase is None:
        raise RuntimeError("neo4j is required")

    auth = (user, password) if user or password else None
    driver = GraphDatabase.driver(
        uri,
        auth=auth,
        max_connection_lifetime=900,
        liveness_check_timeout=5.0,
        max_connection_pool_size=pool_size,
        connection_acquisition_timeout=20.0,
        connection_timeout=10.0,
        keep_alive=True,
    )
    try:
        driver.verify_connectivity(**({"database": database} if database else {}))
        LOGGER.info("Neo4j connection ready")
    except Exception as exc:  # pragma: no cover - depends on runtime services
        LOGGER.warning("Neo4j connectivity check failed: %s", exc)
    return driver


def get_neo4j_driver(settings: AppSettings | None = None):
    """Return the cached Neo4j driver when configured."""
    resolved = settings or get_settings()
    if not resolved.neo4j_enabled:
        return None
    return _build_driver(
        resolved.neo4j_uri,
        resolved.neo4j_user,
        resolved.neo4j_password,
        resolved.neo4j_database,
        resolved.neo4j_pool_size,
    )


def get_neo4j_status(settings: AppSettings | None = None) -> str:
    """Return a lightweight availability status for Neo4j."""
    resolved = settings or get_settings()
    if not resolved.neo4j_enabled:
        return "disabled"
    try:
        driver = get_neo4j_driver(resolved)
        return "connected" if driver is not None else "disabled"
    except Exception as exc:  # pragma: no cover - depends on runtime services
        LOGGER.warning("Neo4j driver unavailable: %s", exc)
        return "unavailable"


def run_read_query(
    statement: str,
    parameters: dict[str, object] | None = None,
    settings: AppSettings | None = None,
    max_retries: int = 2,
) -> list[dict[str, object]]:
    """Run a read query with retry handling for transient Neo4j failures."""
    resolved = settings or get_settings()
    driver = get_neo4j_driver(resolved)
    if driver is None:
        return []

    for attempt in range(max_retries + 1):
        try:
            with driver.session(**_session_kwargs(resolved)) as session:
                return [record.data() for record in session.run(statement, parameters or {})]
        except TRANSIENT_ERRORS as exc:
            if attempt >= max_retries:
                raise
            LOGGER.warning(
                "Neo4j transient read failure attempt=%s/%s error=%s",
                attempt + 1,
                max_retries + 1,
                exc,
            )
            time.sleep(1.5 * (attempt + 1))
    return []


def run_write_query(
    statement: str,
    parameters: dict[str, object] | None = None,
    settings: AppSettings | None = None,
    max_retries: int = 2,
) -> None:
    """Run a write query with retry handling for transient Neo4j failures."""
    resolved = settings or get_settings()
    driver = get_neo4j_driver(resolved)
    if driver is None:
        return

    for attempt in range(max_retries + 1):
        try:
            with driver.session(**_session_kwargs(resolved)) as session:
                session.run(statement, parameters or {}).consume()
                return
        except TRANSIENT_ERRORS as exc:
            if attempt >= max_retries:
                raise
            LOGGER.warning(
                "Neo4j transient write failure attempt=%s/%s error=%s",
                attempt + 1,
                max_retries + 1,
                exc,
            )
            time.sleep(1.5 * (attempt + 1))

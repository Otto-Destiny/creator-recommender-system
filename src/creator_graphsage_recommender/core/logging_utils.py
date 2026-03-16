"""Shared logging helpers."""

from __future__ import annotations

import logging
import os


def configure_logging() -> None:
    """Configure process-wide logging once."""
    if logging.getLogger().handlers:
        return

    log_level = os.environ.get("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)


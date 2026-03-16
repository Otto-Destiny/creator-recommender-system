"""S3 and local artifact helpers."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import polars as pl

from creator_graphsage_recommender.core.logging_utils import get_logger
from creator_graphsage_recommender.core.settings import AppSettings

try:
    import boto3
except ImportError:  # pragma: no cover
    boto3 = None

LOGGER = get_logger(__name__)


class ObjectStore:
    """Read and write parquet or JSON artifacts from local disk or S3."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.cache_root = settings.runtime_cache_dir
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self._client = None

    @property
    def is_local_only(self) -> bool:
        return bool(self.settings.local_artifact_dir) or not self.settings.model_bucket_name

    def _client_or_raise(self):
        if self._client is None:
            if boto3 is None:
                raise RuntimeError("boto3 is required for S3 operations")
            self._client = boto3.client("s3", region_name=self.settings.aws_region or None)
        return self._client

    def _local_source_path(self, object_key: str) -> Path:
        base_dir = Path(self.settings.local_artifact_dir or self.settings.local_state_dir)
        return base_dir / object_key

    def local_cache_path(self, object_key: str) -> Path:
        cache_path = self.cache_root / object_key
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        return cache_path

    def download(self, object_key: str, force: bool = False) -> Path:
        target_path = self.local_cache_path(object_key)
        if target_path.exists() and not force:
            return target_path

        if self.is_local_only:
            source_path = self._local_source_path(object_key)
            if not source_path.exists():
                raise FileNotFoundError(f"Artifact not found at {source_path}")
            shutil.copy2(source_path, target_path)
            return target_path

        client = self._client_or_raise()
        client.download_file(self.settings.model_bucket_name, object_key, str(target_path))
        return target_path

    def upload(self, source_path: Path, object_key: str) -> None:
        if self.is_local_only:
            destination = self._local_source_path(object_key)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, destination)
            return

        client = self._client_or_raise()
        client.upload_file(str(source_path), self.settings.model_bucket_name, object_key)

    def save_json(self, payload: dict[str, object], object_key: str) -> Path:
        target_path = self.local_cache_path(object_key)
        target_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.upload(target_path, object_key)
        return target_path

    def load_json(self, object_key: str) -> dict[str, object]:
        return json.loads(self.download(object_key).read_text(encoding="utf-8"))

    def save_parquet(self, frame: pl.DataFrame, object_key: str) -> Path:
        target_path = self.local_cache_path(object_key)
        frame.write_parquet(target_path)
        self.upload(target_path, object_key)
        return target_path

    def load_parquet(self, object_key: str) -> pl.DataFrame:
        return pl.read_parquet(self.download(object_key))

    def write_bytes(self, payload: bytes, object_key: str) -> Path:
        target_path = self.local_cache_path(object_key)
        target_path.write_bytes(payload)
        self.upload(target_path, object_key)
        return target_path

    def read_bytes(self, object_key: str) -> bytes:
        return self.download(object_key).read_bytes()


def latest_or_default_feature_manifest(store: ObjectStore) -> dict[str, object]:
    """Return a feature manifest or a safe empty fallback."""
    try:
        return store.load_json(store.settings.feature_manifest_key)
    except FileNotFoundError:
        LOGGER.info("No feature manifest found yet; starting from an empty state")
        return {}

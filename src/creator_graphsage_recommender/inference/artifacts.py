"""Artifact registry for online inference."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import threading

import numpy as np
import polars as pl
import torch

from creator_graphsage_recommender.core.cache import get_json, set_json
from creator_graphsage_recommender.core.settings import AppSettings, get_settings
from creator_graphsage_recommender.core.storage import ObjectStore
from creator_graphsage_recommender.models.graphsage import CreatorGraphSageModel


@dataclass(slots=True)
class LoadedArtifacts:
    version: str
    model: CreatorGraphSageModel
    creator_store: pl.DataFrame
    creator_embeddings: pl.DataFrame
    viewer_embeddings: pl.DataFrame
    creator_index: dict[str, int]
    viewer_index: dict[str, int]
    creator_matrix: np.ndarray
    loaded_at: str


class ArtifactRegistry:
    """Load and hot-swap active model artifacts."""

    def __init__(self, settings: AppSettings | None = None):
        self.settings = settings or get_settings()
        self.store = ObjectStore(self.settings)
        self._lock = threading.RLock()
        self._loaded: LoadedArtifacts | None = None

    @property
    def loaded(self) -> LoadedArtifacts:
        if self._loaded is None:
            self.refresh(force=True)
        return self._loaded  # type: ignore[return-value]

    def status(self) -> dict[str, object]:
        current = self._loaded
        return {
            "version": current.version if current else "",
            "loaded_at": current.loaded_at if current else "",
            "creator_count": int(len(current.creator_store)) if current else 0,
        }

    def refresh(self, force: bool = False) -> LoadedArtifacts:
        with self._lock:
            manifest = self._load_manifest(force=force)
            if self._loaded is not None and self._loaded.version == manifest["version"] and not force:
                return self._loaded

            checkpoint = torch.load(self.store.download(manifest["model_path"], force=force), map_location="cpu")
            model = CreatorGraphSageModel(
                viewer_input_dim=checkpoint["viewer_input_dim"],
                creator_input_dim=checkpoint["creator_input_dim"],
                hidden_dim=checkpoint["hidden_dim"],
                embed_dim=checkpoint["embed_dim"],
                dropout=checkpoint["dropout"],
            )
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()

            creator_embeddings = self.store.load_parquet(manifest["creator_embeddings_path"])
            viewer_embeddings = self.store.load_parquet(manifest["viewer_embeddings_path"])
            creator_store = self.store.load_parquet(self.settings.creator_store_key)
            creator_matrix = np.vstack(
                [np.array(item, dtype=np.float32) for item in creator_embeddings["graph_embedding"].to_list()]
            )

            loaded = LoadedArtifacts(
                version=manifest["version"],
                model=model,
                creator_store=creator_store,
                creator_embeddings=creator_embeddings,
                viewer_embeddings=viewer_embeddings,
                creator_index={
                    creator_id: index for index, creator_id in enumerate(creator_embeddings["CreatorID"].to_list())
                },
                viewer_index={
                    viewer_id: index for index, viewer_id in enumerate(viewer_embeddings["ViewerID"].to_list())
                },
                creator_matrix=creator_matrix,
                loaded_at=datetime.now(timezone.utc).isoformat(),
            )
            self._loaded = loaded
            return loaded

    def _load_manifest(self, force: bool = False) -> dict[str, object]:
        if not force:
            cached = get_json("artifact:latest", self.settings)
            if cached:
                return cached

        manifest = self.store.load_json(self.settings.latest_manifest_key)
        set_json("artifact:latest", manifest, ttl_seconds=self.settings.artifact_refresh_interval, settings=self.settings)
        return manifest

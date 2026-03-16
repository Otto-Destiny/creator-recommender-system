"""GraphSAGE training and export pipeline."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
import torch
from torch import nn

from creator_graphsage_recommender.core.logging_utils import get_logger
from creator_graphsage_recommender.core.settings import AppSettings, get_settings
from creator_graphsage_recommender.core.storage import ObjectStore
from creator_graphsage_recommender.core.types import ArtifactManifest
from creator_graphsage_recommender.models.graphsage import (
    CREATOR_NUMERIC_COLUMNS,
    VIEWER_NUMERIC_COLUMNS,
    CreatorGraphSageModel,
    build_graph_artifacts,
)

LOGGER = get_logger(__name__)


def _negative_sample(num_creators: int, positive_edges: torch.Tensor, ratio: int) -> tuple[torch.Tensor, torch.Tensor]:
    count = positive_edges.size(1) * ratio
    viewer_indices = positive_edges[0].repeat_interleave(ratio)
    creator_indices = torch.randint(0, num_creators, (count,), device=positive_edges.device)
    return viewer_indices, creator_indices


def _pair_loss(
    model: CreatorGraphSageModel,
    embedding_dict: dict[str, torch.Tensor],
    positive_edges: torch.Tensor,
    negative_ratio: int,
) -> torch.Tensor:
    if positive_edges.size(1) == 0:
        return torch.tensor(0.0, device=embedding_dict["viewer"].device)

    viewer_embeddings = embedding_dict["viewer"][positive_edges[0]]
    creator_embeddings = embedding_dict["creator"][positive_edges[1]]
    positive_logits = model.score_pairs(viewer_embeddings, creator_embeddings)

    negative_viewers, negative_creators = _negative_sample(
        embedding_dict["creator"].size(0),
        positive_edges,
        negative_ratio,
    )
    negative_logits = model.score_pairs(
        embedding_dict["viewer"][negative_viewers],
        embedding_dict["creator"][negative_creators],
    )

    criterion = nn.BCEWithLogitsLoss()
    positive_labels = torch.ones_like(positive_logits)
    negative_labels = torch.zeros_like(negative_logits)
    return criterion(positive_logits, positive_labels) + criterion(negative_logits, negative_labels)


def _evaluate(
    model: CreatorGraphSageModel,
    embedding_dict: dict[str, torch.Tensor],
    positive_edges: torch.Tensor,
    negative_ratio: int,
) -> float:
    if positive_edges.size(1) == 0:
        return 0.5

    with torch.no_grad():
        positive_scores = torch.sigmoid(
            model.score_pairs(
                embedding_dict["viewer"][positive_edges[0]],
                embedding_dict["creator"][positive_edges[1]],
            )
        ).cpu().numpy()
        negative_viewers, negative_creators = _negative_sample(
            embedding_dict["creator"].size(0),
            positive_edges,
            negative_ratio,
        )
        negative_scores = torch.sigmoid(
            model.score_pairs(
                embedding_dict["viewer"][negative_viewers],
                embedding_dict["creator"][negative_creators],
            )
        ).cpu().numpy()
    scores = np.concatenate([positive_scores, negative_scores])
    labels = np.concatenate([np.ones(len(positive_scores)), np.zeros(len(negative_scores))])
    return float(roc_auc_score(labels, scores))


def _checkpoint_payload(model: CreatorGraphSageModel, settings: AppSettings) -> dict[str, object]:
    return {
        "state_dict": model.state_dict(),
        "viewer_input_dim": model.viewer_input_dim,
        "creator_input_dim": model.creator_input_dim,
        "hidden_dim": model.hidden_dim,
        "embed_dim": model.embed_dim,
        "dropout": model.dropout,
        "viewer_numeric_columns": VIEWER_NUMERIC_COLUMNS,
        "creator_numeric_columns": CREATOR_NUMERIC_COLUMNS,
        "graph_neighbors": list(settings.graph_neighbors),
    }


def run(settings: AppSettings | None = None) -> dict[str, object]:
    resolved = settings or get_settings()
    store = ObjectStore(resolved)
    viewers = store.load_parquet(resolved.viewer_store_key)
    creators = store.load_parquet(resolved.creator_store_key)
    edges = store.load_parquet(resolved.graph_edges_key)

    graph_artifacts = build_graph_artifacts(viewers, creators, edges)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graph_artifacts.data = graph_artifacts.data.to(device)
    graph_artifacts.positive_edges = {
        name: edge_tensor.to(device) for name, edge_tensor in graph_artifacts.positive_edges.items()
    }

    model = CreatorGraphSageModel(
        viewer_input_dim=graph_artifacts.data["viewer"].x.size(1),
        creator_input_dim=graph_artifacts.data["creator"].x.size(1),
        hidden_dim=resolved.graph_hidden_dim,
        embed_dim=resolved.graph_embed_dim,
        dropout=resolved.graph_dropout,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=resolved.graph_lr,
        weight_decay=resolved.graph_weight_decay,
    )

    best_state = None
    best_auc = 0.0
    for epoch in range(resolved.graph_epochs):
        model.train()
        optimizer.zero_grad()
        embedding_dict = model(graph_artifacts.data)
        loss = _pair_loss(model, embedding_dict, graph_artifacts.positive_edges["train"], resolved.graph_negative_ratio)
        loss.backward()
        optimizer.step()

        model.eval()
        evaluation_embeddings = model(graph_artifacts.data)
        val_auc = _evaluate(
            model,
            evaluation_embeddings,
            graph_artifacts.positive_edges["validation"],
            resolved.graph_negative_ratio,
        )
        LOGGER.info("Epoch %s loss=%.4f val_auc=%.4f", epoch + 1, float(loss.detach().cpu()), val_auc)
        if val_auc >= best_auc:
            best_auc = val_auc
            best_state = _checkpoint_payload(model, resolved)

    if best_state is None:
        best_state = _checkpoint_payload(model, resolved)
    model.load_state_dict(best_state["state_dict"])
    model.eval()
    final_embeddings = model(graph_artifacts.data)

    version_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    version_prefix = resolved.versioned_model_prefix(version_tag)
    local_model_path = store.local_cache_path(f"{version_prefix}/model.pt")
    local_model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, local_model_path)
    store.upload(local_model_path, f"{version_prefix}/model.pt")

    creator_embeddings = pl.DataFrame(
        {
            "CreatorID": graph_artifacts.creator_ids,
            "graph_embedding": final_embeddings["creator"].detach().cpu().numpy().tolist(),
        }
    ).with_columns(pl.col("graph_embedding").cast(pl.Array(pl.Float32, resolved.graph_embed_dim)))
    viewer_embeddings = pl.DataFrame(
        {
            "ViewerID": graph_artifacts.viewer_ids,
            "graph_embedding": final_embeddings["viewer"].detach().cpu().numpy().tolist(),
        }
    ).with_columns(pl.col("graph_embedding").cast(pl.Array(pl.Float32, resolved.graph_embed_dim)))

    creator_embeddings_key = f"{version_prefix}/creator_embeddings.parquet"
    viewer_embeddings_key = f"{version_prefix}/viewer_embeddings.parquet"
    store.save_parquet(creator_embeddings, creator_embeddings_key)
    store.save_parquet(viewer_embeddings, viewer_embeddings_key)

    normalization_payload = {
        "viewer_input_dim": model.viewer_input_dim,
        "creator_input_dim": model.creator_input_dim,
        "hidden_dim": model.hidden_dim,
        "embed_dim": model.embed_dim,
        "best_validation_auc": best_auc,
        "test_auc": _evaluate(
            model,
            final_embeddings,
            graph_artifacts.positive_edges["test"],
            resolved.graph_negative_ratio,
        ),
    }
    feature_schema_payload = {
        "viewer_numeric_columns": VIEWER_NUMERIC_COLUMNS,
        "creator_numeric_columns": CREATOR_NUMERIC_COLUMNS,
    }
    normalization_key = f"{version_prefix}/normalization.json"
    feature_schema_key = f"{version_prefix}/feature_schema.json"
    store.save_json(normalization_payload, normalization_key)
    store.save_json(feature_schema_payload, feature_schema_key)

    manifest = ArtifactManifest(
        version=version_tag,
        model_path=f"{version_prefix}/model.pt",
        creator_embeddings_path=creator_embeddings_key,
        viewer_embeddings_path=viewer_embeddings_key,
        normalization_path=normalization_key,
        feature_schema_path=feature_schema_key,
        exported_at=datetime.now(timezone.utc).isoformat(),
    )
    store.save_json(manifest.to_dict(), resolved.latest_manifest_key)

    return {
        "status": "success",
        "version": version_tag,
        "validation_auc": best_auc,
        "creator_rows": len(creator_embeddings),
        "viewer_rows": len(viewer_embeddings),
    }

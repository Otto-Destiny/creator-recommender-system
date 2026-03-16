"""GraphSAGE model and feature tensor helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv

CREATOR_NUMERIC_COLUMNS = [
    "FollowersCount",
    "total_views",
    "TotalVideoCount",
    "VideosLast3Days",
    "VideosThisMonth",
    "VideosLastMonth",
    "location_bucket",
    "region_bucket",
    "IsVerified",
    "IsPlusVerified",
]
VIEWER_NUMERIC_COLUMNS = [
    "FollowersCount",
    "location_bucket",
    "region_bucket",
    "IsVerified",
    "IsPlusVerified",
    "AllowFollowing",
]


def _matrix_from_series(series: pl.Series) -> np.ndarray:
    values = [np.array(item, dtype=np.float32) for item in series.to_list()]
    return np.vstack(values).astype(np.float32) if values else np.zeros((0, 0), dtype=np.float32)


def creator_feature_matrix(frame: pl.DataFrame) -> np.ndarray:
    vector_part = _matrix_from_series(frame["creator_embedding"])
    numeric_part = (
        frame.select([pl.col(name).fill_null(0).cast(pl.Float32) for name in CREATOR_NUMERIC_COLUMNS])
        .to_numpy()
        .astype(np.float32)
    )
    return np.hstack([vector_part, numeric_part]) if len(frame) else np.zeros((0, 0), dtype=np.float32)


def viewer_feature_matrix(frame: pl.DataFrame) -> np.ndarray:
    vector_part = _matrix_from_series(frame["viewer_embedding"])
    numeric_part = (
        frame.select([pl.col(name).fill_null(0).cast(pl.Float32) for name in VIEWER_NUMERIC_COLUMNS])
        .to_numpy()
        .astype(np.float32)
    )
    return np.hstack([vector_part, numeric_part]) if len(frame) else np.zeros((0, 0), dtype=np.float32)


@dataclass(slots=True)
class GraphArtifacts:
    data: HeteroData
    viewer_index: dict[str, int]
    creator_index: dict[str, int]
    viewer_ids: list[str]
    creator_ids: list[str]
    positive_edges: dict[str, torch.Tensor]


class LinkPredictor(nn.Module):
    """Pair scorer used after GraphSAGE encoders."""

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embedding_dim * 4, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, 1),
        )

    def forward(self, viewer_embedding: torch.Tensor, creator_embedding: torch.Tensor) -> torch.Tensor:
        features = torch.cat(
            [
                viewer_embedding,
                creator_embedding,
                torch.abs(viewer_embedding - creator_embedding),
                viewer_embedding * creator_embedding,
            ],
            dim=-1,
        )
        return self.network(features).squeeze(-1)


class CreatorGraphSageModel(nn.Module):
    """Heterogeneous GraphSAGE model."""

    def __init__(
        self,
        viewer_input_dim: int,
        creator_input_dim: int,
        hidden_dim: int,
        embed_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.viewer_input_dim = viewer_input_dim
        self.creator_input_dim = creator_input_dim
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.dropout = dropout

        self.viewer_linear = nn.Linear(viewer_input_dim, hidden_dim)
        self.creator_linear = nn.Linear(creator_input_dim, hidden_dim)

        relation_shapes = {
            ("viewer", "engaged", "creator"): SAGEConv((-1, -1), hidden_dim),
            ("creator", "engaged_by", "viewer"): SAGEConv((-1, -1), hidden_dim),
            ("viewer", "follow", "creator"): SAGEConv((-1, -1), hidden_dim),
            ("creator", "followed_by", "viewer"): SAGEConv((-1, -1), hidden_dim),
            ("creator", "coaudience", "creator"): SAGEConv((-1, -1), hidden_dim),
        }
        self.conv_one = HeteroConv(relation_shapes, aggr="sum")
        self.conv_two = HeteroConv(
            {key: SAGEConv((-1, -1), embed_dim) for key in relation_shapes},
            aggr="sum",
        )
        self.predictor = LinkPredictor(embed_dim)

    def forward(self, data: HeteroData) -> dict[str, torch.Tensor]:
        x_dict = {
            "viewer": F.relu(self.viewer_linear(data["viewer"].x)),
            "creator": F.relu(self.creator_linear(data["creator"].x)),
        }
        x_dict = self.conv_one(x_dict, data.edge_index_dict)
        x_dict = {key: F.dropout(F.relu(value), p=self.dropout, training=self.training) for key, value in x_dict.items()}
        x_dict = self.conv_two(x_dict, data.edge_index_dict)
        return x_dict

    def score_pairs(self, viewer_embedding: torch.Tensor, creator_embedding: torch.Tensor) -> torch.Tensor:
        return self.predictor(viewer_embedding, creator_embedding)


def build_graph_artifacts(
    viewers: pl.DataFrame,
    creators: pl.DataFrame,
    edges: pl.DataFrame,
) -> GraphArtifacts:
    """Build HeteroData and id lookup tables from parquet stores."""
    viewer_ids = viewers["ViewerID"].to_list()
    creator_ids = creators["CreatorID"].to_list()
    viewer_index = {viewer_id: index for index, viewer_id in enumerate(viewer_ids)}
    creator_index = {creator_id: index for index, creator_id in enumerate(creator_ids)}

    data = HeteroData()
    data["viewer"].x = torch.tensor(viewer_feature_matrix(viewers), dtype=torch.float32)
    data["creator"].x = torch.tensor(creator_feature_matrix(creators), dtype=torch.float32)

    edge_tables: dict[str, list[list[int]]] = {
        "engaged": [[], []],
        "engaged_by": [[], []],
        "follow": [[], []],
        "followed_by": [[], []],
        "coaudience": [[], []],
    }
    positive_edges: dict[str, list[list[int]]] = {"train": [[], []], "validation": [[], []], "test": [[], []]}

    split_cutoffs = _split_cutoffs(edges)
    for row in edges.iter_rows(named=True):
        source_id = row["source_id"]
        target_id = row["target_id"]
        edge_type = row["edge_type"]
        if edge_type in {"engaged", "follow"}:
            if source_id not in viewer_index or target_id not in creator_index:
                continue
            edge_tables[edge_type][0].append(viewer_index[source_id])
            edge_tables[edge_type][1].append(creator_index[target_id])
            reverse_key = "engaged_by" if edge_type == "engaged" else "followed_by"
            edge_tables[reverse_key][0].append(creator_index[target_id])
            edge_tables[reverse_key][1].append(viewer_index[source_id])

            split_name = _assign_split(row.get("createdAt"), split_cutoffs)
            positive_edges[split_name][0].append(viewer_index[source_id])
            positive_edges[split_name][1].append(creator_index[target_id])
        elif edge_type == "coaudience":
            if source_id not in creator_index or target_id not in creator_index:
                continue
            edge_tables["coaudience"][0].append(creator_index[source_id])
            edge_tables["coaudience"][1].append(creator_index[target_id])

    data["viewer", "engaged", "creator"].edge_index = torch.tensor(edge_tables["engaged"], dtype=torch.long)
    data["creator", "engaged_by", "viewer"].edge_index = torch.tensor(edge_tables["engaged_by"], dtype=torch.long)
    data["viewer", "follow", "creator"].edge_index = torch.tensor(edge_tables["follow"], dtype=torch.long)
    data["creator", "followed_by", "viewer"].edge_index = torch.tensor(edge_tables["followed_by"], dtype=torch.long)
    data["creator", "coaudience", "creator"].edge_index = torch.tensor(edge_tables["coaudience"], dtype=torch.long)

    positive_edge_tensors = {
        key: torch.tensor(value, dtype=torch.long) if value[0] else torch.empty((2, 0), dtype=torch.long)
        for key, value in positive_edges.items()
    }
    return GraphArtifacts(
        data=data,
        viewer_index=viewer_index,
        creator_index=creator_index,
        viewer_ids=viewer_ids,
        creator_ids=creator_ids,
        positive_edges=positive_edge_tensors,
    )


def _split_cutoffs(edges: pl.DataFrame) -> tuple[object, object]:
    timestamps = [value for value in edges["createdAt"].to_list() if value is not None]
    if len(timestamps) < 3:
        return (None, None)
    ordered = sorted(timestamps)
    return (ordered[int(len(ordered) * 0.7)], ordered[int(len(ordered) * 0.85)])


def _assign_split(created_at: object, cutoffs: tuple[object, object]) -> str:
    if created_at is None or cutoffs[0] is None:
        return "train"
    if created_at < cutoffs[0]:
        return "train"
    if created_at < cutoffs[1]:
        return "validation"
    return "test"

"""Command line dispatcher for jobs and service."""

from __future__ import annotations

import argparse
import json

from creator_graphsage_recommender.api.main import run as run_api
from creator_graphsage_recommender.jobs import creator_store, graph_dataset, neo4j_sync, video_features
from creator_graphsage_recommender.training.train_graphsage import run as train_graphsage


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="creator-graphsage")
    subparsers = parser.add_subparsers(dest="command", required=True)

    video_parser = subparsers.add_parser("video-embeddings")
    video_parser.add_argument("--limit", type=int, default=None)

    subparsers.add_parser("creator-store")
    subparsers.add_parser("graph-dataset")
    subparsers.add_parser("neo4j-sync")
    subparsers.add_parser("train-graphsage")
    subparsers.add_parser("serve")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "video-embeddings":
        result = video_features.run(limit=args.limit)
    elif args.command == "creator-store":
        result = creator_store.run()
    elif args.command == "graph-dataset":
        result = graph_dataset.run()
    elif args.command == "neo4j-sync":
        result = neo4j_sync.run()
    elif args.command == "train-graphsage":
        result = train_graphsage()
    elif args.command == "serve":
        run_api()
        return
    else:  # pragma: no cover
        raise ValueError(f"Unsupported command: {args.command}")

    print(json.dumps(result, indent=2, default=str))

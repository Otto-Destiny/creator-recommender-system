<p align="center">
  <img src="assets/hero-banner.svg" alt="GraphSAGE Creator Recommender banner" width="100%" />
</p>

<p align="center">
  <img
    src="assets/stack-strip.svg"
    alt="Stack banners for Python, PyTorch, PyTorch Geometric, GraphSAGE, FastAPI, Polars, FastEmbed, MongoDB, Neo4j, Redis, S3, Docker, and Kubernetes"
    width="100%"
  />
</p>

<h1 align="center">GraphSAGE Creator Recommender</h1>

<p align="center">
  A production-oriented creator recommendation platform built around a heterogeneous GraphSAGE model, parquet feature stores, Neo4j-backed candidate retrieval, versioned model artifacts, Redis-assisted online serving, and Kubernetes-native operations.
</p>

This repository is designed as a complete standalone system. It covers the full lifecycle of creator recommendation:

- feature extraction from source data
- creator and viewer representation building
- graph assembly
- model training and export
- online inference
- artifact refresh
- Kubernetes deployment

## Overview

The project recommends creators to viewers by learning relationships across content consumption, follow behavior, and shared audience structure.

Instead of ranking creators only with flat heuristics, it builds a graph with:

- viewer nodes
- creator nodes
- viewer-to-creator engagement edges
- viewer-to-creator follow edges
- creator-to-creator co-audience edges

The training pipeline turns that graph into dense embeddings with GraphSAGE and uses a learned link predictor to score likely viewer-to-creator matches. The serving layer then combines:

- Neo4j-backed candidate generation for graph-local retrieval
- GraphSAGE scoring for personalized ranking
- rule-based filtering for safety and eligibility
- fallback ranking for low-signal or cold-start viewers
- Redis response caching for faster repeat requests

## Why This Project Exists

This system is meant for teams that need more than a basic popularity feed. It is structured to support:

- personalized creator discovery
- evolving graph relationships over time
- reusable feature stores
- versioned training artifacts
- clean containerized deployment
- local development without mandatory cloud dependencies

## Core Capabilities

- Incremental video text embedding with `fastembed`
- Creator-level feature store built from recent content and profile metadata
- Viewer-level feature store built from recent engagement history
- Multi-relation graph construction for GraphSAGE training
- Neo4j sync job for graph publishing and candidate traversal
- GPU-ready training job with validation AUC tracking
- Versioned model artifact export to local storage or S3
- Online inference service with artifact hot refresh and Neo4j-backed retrieval
- Redis cache for recommendations and manifest lookups
- Kubernetes manifests for inference, feature jobs, and training

## System Architecture

```text
                     +----------------------+
                     |      MongoDB         |
                     |  videos              |
                     |  userprofiles        |
                     |  watch interactions  |
                     |  follows             |
                     |  blocks              |
                     +----------+-----------+
                                |
                                v
                 +--------------+---------------+
                 |   Offline Feature Pipeline   |
                 |                              |
                 |  1. video-embeddings         |
                 |  2. creator-store            |
                 |  3. graph-dataset            |
                 +--------------+---------------+
                                |
                                v
                     +----------+-----------+
                     |  Feature Artifacts   |
                     |  parquet + manifest  |
                     |  local or S3         |
                     +----------+-----------+
                                |
                                v
                     +----------+-----------+
                     |       Neo4j          |
                     | nodes + relations    |
                     | candidate traversal  |
                     +----------+-----------+
                                |
                                v
                     +----------+-----------+
                     |  train-graphsage     |
                     |  GraphSAGE + scorer  |
                     +----------+-----------+
                                |
                                v
                  +-------------+--------------+
                  |   Versioned Model Store    |
                  |  model.pt                  |
                  |  creator_embeddings        |
                  |  viewer_embeddings         |
                  |  normalization.json        |
                  |  feature_schema.json       |
                  |  latest manifest           |
                  +-------------+--------------+
                                |
                                v
                   +------------+-------------+
                   |   FastAPI Inference      |
                   |   /recommend             |
                   |   /health                |
                   |   /artifact-status       |
                   +------------+-------------+
                                |
            +-------------------+-------------------+
            |                                       |
            v                                       v
  +---------+-----------+               +-----------+--------+
  |       Neo4j         |               |       Redis        |
  | candidate retrieval |               | response + manifest|
  +---------------------+               +--------------------+
```

## End-to-End Flow

### 1. Video Embedding Pipeline

The `video-embeddings` job reads active videos from MongoDB, normalizes text fields, and generates dense vectors with the `BAAI/bge-small-en-v1.5` embedding model.

Fields used at this stage include:

- `UserID`
- `Category`
- `Description`
- `LlmDescription`
- `Views`
- `createdAt`

Output:

- `feature_stores/video_embeddings.parquet`
- updated feature manifest with row counts and watermark timestamp

### 2. Creator Feature Store Pipeline

The `creator-store` job converts video-level data into creator-level features.

It does this by:

- averaging up to the most recent 50 video embeddings per creator
- aggregating creator video stats such as total views and upload activity
- joining user profile metadata
- computing stable numeric buckets for location and region fields

Important creator features include:

- creator embedding vector
- follower count
- total views
- total video count
- videos in the last 3 days
- videos this month
- videos last month
- location bucket
- region bucket
- verification flags
- follow eligibility
- account status

Output:

- `feature_stores/creator_feature_store_v1.parquet`

### 3. Graph Dataset Pipeline

The `graph-dataset` job builds the graph-ready training inputs.

It reads:

- recent watch interaction events
- follow edges
- creator feature store

It then:

- builds viewer embeddings as weighted averages of engaged creators
- creates engagement edges from viewer to creator
- creates follow edges from viewer to creator
- derives creator-to-creator co-audience edges from shared viewers

The viewer embedding stage uses:

- up to 50 recent creator interactions per viewer
- interaction value weighting
- recency decay weighting

Outputs:

- `feature_stores/viewer_feature_store_v1.parquet`
- `feature_stores/graph_edges_v1.parquet`

### 4. Neo4j Sync Pipeline

The `neo4j-sync` job publishes the assembled graph into Neo4j using the same viewer, creator, and relationship data already produced by the offline feature pipeline.

It performs:

- creator node upserts
- viewer node upserts
- aggregated engagement relationship upserts
- aggregated follow relationship upserts
- creator-to-creator co-audience relationship upserts
- stale node and relationship cleanup with a sync version marker

This makes Neo4j the live traversal backend for candidate generation while keeping model scoring in GraphSAGE.

### 5. Training Pipeline

The `train-graphsage` job loads the viewer store, creator store, and graph edge store, then constructs a heterogeneous graph for training.

Training flow:

1. build numeric feature tensors for viewer and creator nodes
2. construct multi-relation edge indices
3. split positive viewer-to-creator edges into train, validation, and test sets based on event time order
4. train GraphSAGE with negative sampling and binary link prediction loss
5. track validation AUC across epochs
6. export the best checkpoint and embedding tables

Outputs:

- `models/graphsage/<version>/model.pt`
- `models/graphsage/<version>/creator_embeddings.parquet`
- `models/graphsage/<version>/viewer_embeddings.parquet`
- `models/graphsage/<version>/normalization.json`
- `models/graphsage/<version>/feature_schema.json`
- `models/graphsage/latest/artifact_manifest.json`

### 6. Online Inference Pipeline

The FastAPI service loads the latest manifest, downloads the active artifacts, and serves creator recommendations through `POST /recommend`.

Inference flow:

1. refresh artifact manifest if needed
2. check Redis cache for an existing response
3. fetch the viewer profile, followees, and blocked relationships
4. request personalized creator candidates from Neo4j when available
5. derive the viewer embedding
6. rerank Neo4j candidates with the GraphSAGE link predictor
7. backfill from broader GraphSAGE ranking and deterministic fallback if needed
8. cache the final response in Redis

## Graph Design

### Node Types

- `viewer`
- `creator`

### Edge Types

- `viewer -> creator : engaged`
- `creator -> viewer : engaged_by`
- `viewer -> creator : follow`
- `creator -> viewer : followed_by`
- `creator -> creator : coaudience`

### Viewer Features

Viewer nodes combine:

- aggregated creator embedding history
- follower count
- location bucket
- region bucket
- verification flags
- allow-following flag

### Creator Features

Creator nodes combine:

- aggregated creator content embedding
- follower count
- total views
- upload frequency statistics
- location bucket
- region bucket
- verification flags

### Model Definition

The model uses:

- a linear projection for viewer inputs
- a linear projection for creator inputs
- two heterogeneous GraphSAGE convolution blocks
- dropout between graph layers
- an MLP link predictor over concatenated pair features

Relations are aggregated with `HeteroConv` and `SAGEConv`.

### Training Objective

The learning objective is binary link prediction:

- positive examples come from observed viewer-to-creator edges
- negative examples are sampled by pairing observed viewers with random creators
- optimization uses `BCEWithLogitsLoss`
- validation quality is measured with ROC AUC

## Serving Strategy

The online path intentionally uses a hybrid strategy.

### Personalized Ranker

If a viewer has a stored embedding or enough recent interaction history, the service:

- fetches graph-local creator candidates from Neo4j
- derives a viewer representation
- filters in only eligible creator candidates
- scores viewer/creator pairs with the trained model
- blends GraphSAGE probability with a small Neo4j signal prior
- sorts by predicted score

### Fallback Ranker

If the graph path returns too few items, the service falls back to creator-store ranking using:

- follow eligibility
- active account status
- location match when available
- plus verification
- verification
- total views

This allows the service to stay responsive for:

- cold-start viewers
- sparse-history viewers
- partial artifact scenarios

### Online Filters

Before a creator can appear in the final output, the service excludes:

- the requesting viewer
- blocked relationships in either direction
- already-followed creators
- accounts that are not active
- accounts that do not allow following

## Artifact Strategy

All offline and training outputs are written through a single object-store abstraction that supports:

- local filesystem mode
- S3-backed mode

### Feature Keys

| Artifact | Default key |
| --- | --- |
| Video embeddings | `feature_stores/video_embeddings.parquet` |
| Creator store | `feature_stores/creator_feature_store_v1.parquet` |
| Viewer store | `feature_stores/viewer_feature_store_v1.parquet` |
| Graph edges | `feature_stores/graph_edges_v1.parquet` |
| Feature manifest | `feature_stores/feature_manifest.json` |

### Model Keys

| Artifact | Default key |
| --- | --- |
| Latest manifest | `models/graphsage/latest/artifact_manifest.json` |
| Versioned checkpoint | `models/graphsage/<version>/model.pt` |
| Creator graph embeddings | `models/graphsage/<version>/creator_embeddings.parquet` |
| Viewer graph embeddings | `models/graphsage/<version>/viewer_embeddings.parquet` |
| Model metadata | `models/graphsage/<version>/normalization.json` |
| Feature schema | `models/graphsage/<version>/feature_schema.json` |

## API

### Recommendation Endpoint

`POST /recommend`

Request body:

```json
{
  "userId": "",
  "limit": 20
}
```

Response body:

```json
{
  "user": "",
  "recommendations": [
    {
      "UserID": "",
      "Name": "",
      "AllowFollowing": true,
      "UserName": "",
      "ProfileImageURL": "",
      "IsPlusVerified": false,
      "IsVerifiedV1": false,
      "FollowersCount": 1200,
      "score": 9150,
      "source": "graphsage"
    }
  ]
}
```

### Administrative Endpoints

- `GET /health`
- `GET /artifact-status`
- `POST /artifact-refresh`
- `POST /` as an alias to the recommendation handler

## Repository Layout

```text
creator-graphsage-recommender/
|-- assets/
|   |-- hero-banner.svg
|   `-- stack-strip.svg
|-- docker/
|   |-- api.Dockerfile
|   |-- jobs.Dockerfile
|   `-- training.Dockerfile
|-- k8s/
|   |-- configmap.yaml
|   |-- feature-jobs.yaml
|   |-- inference.dev.yaml
|   |-- inference.prod.yaml
|   |-- ingress.yaml
|   |-- secrets.template.yaml
|   |-- serviceaccount.template.yaml
|   `-- training.yaml
|-- src/creator_graphsage_recommender/
|   |-- api/
|   |-- core/
|   |-- inference/
|   |-- jobs/
|   |-- models/
|   `-- training/
|-- tests/
|-- .env.example
|-- LICENSE
|-- pyproject.toml
`-- README.md
```

## Commands

After installation, the project exposes these commands:

```bash
creator-graphsage video-embeddings
creator-graphsage creator-store
creator-graphsage graph-dataset
creator-graphsage neo4j-sync
creator-graphsage train-graphsage
creator-graphsage serve
creator-graphsage-api
```

## Local Development

### Prerequisites

- Python 3.10 or newer
- access to the source MongoDB database
- Redis if you want online cache behavior
- S3 if you want remote artifact storage

Redis and S3 are optional for local development because the project can operate with local artifacts.

### Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
```

### Configuration

Create environment variables from `.env.example`.

At minimum, local work usually needs:

- `MONGO_URI`
- `MONGO_DB_NAME`
- `LOCAL_STATE_DIR`

Use `LOCAL_ARTIFACT_DIR` when you want the system to read and write artifacts only from local disk instead of S3.

### Recommended Local Run Order

```bash
creator-graphsage video-embeddings
creator-graphsage creator-store
creator-graphsage graph-dataset
creator-graphsage neo4j-sync
creator-graphsage train-graphsage
creator-graphsage serve
```

## Kubernetes Deployment

The repository includes manifests for:

- CPU inference deployment
- service and autoscaling
- scheduled feature jobs
- scheduled Neo4j graph publishing
- scheduled GPU training
- manual training job
- config and secret templates
- ingress

### Included Schedules

| Job | Schedule |
| --- | --- |
| Video embeddings | `15 * * * *` |
| Creator store | `25 * * * *` |
| Graph dataset | `0 1 * * *` |
| Neo4j sync | `30 1 * * *` |
| Training | `0 2 * * *` |

### Runtime Split

- `docker/api.Dockerfile` for the FastAPI service
- `docker/jobs.Dockerfile` for feature jobs
- `docker/training.Dockerfile` for GraphSAGE training

### Operational Notes

- inference runs as a rolling deployment with health probes
- training runs as a GPU-backed batch job
- feature builders run as CronJobs
- the service account and secret manifests are intentionally blank and environment-driven

## Configuration Reference

### Runtime and Storage

| Variable | Purpose |
| --- | --- |
| `APP_NAME` | application name used in local runtime paths |
| `ENVIRONMENT` | environment label such as `dev` or `prod` |
| `AWS_REGION` | cloud region for S3 client setup |
| `MODEL_BUCKET_NAME` | bucket name for remote artifact storage |
| `FEATURE_PREFIX` | prefix for feature-store object keys |
| `MODEL_PREFIX` | prefix for model artifact object keys |
| `MONGO_URI` | source database connection string |
| `MONGO_DB_NAME` | source database name |
| `REDIS_URL` | Redis connection string |
| `NEO4J_URI` | Neo4j connection string |
| `NEO4J_USER` | Neo4j username |
| `NEO4J_PASSWORD` | Neo4j password |
| `NEO4J_DATABASE` | optional Neo4j database name |
| `LOCAL_STATE_DIR` | local working directory for caches and local artifacts |
| `LOCAL_ARTIFACT_DIR` | override for local-only artifact read and write paths |
| `ARTIFACT_REFRESH_INTERVAL` | manifest cache TTL in seconds |
| `CACHE_TTL_SECONDS` | recommendation cache TTL in seconds |

### API and Ranking

| Variable | Purpose |
| --- | --- |
| `DEFAULT_LIMIT` | default recommendation count |
| `MAX_RECOMMENDATIONS` | hard cap per request |
| `WATCH_HISTORY_LIMIT` | maximum recent high-value interactions used online |
| `HIGH_VALUE_EVENT_FLOOR` | minimum interaction value used for recent online viewer embedding |
| `NEO4J_MAX_CANDIDATES` | maximum Neo4j candidates retrieved before GraphSAGE reranking |
| `NEO4J_SYNC_BATCH_SIZE` | batch size used by the Neo4j publishing job |
| `NEO4J_POOL_SIZE` | Neo4j connection pool size |

### Model and Training

| Variable | Purpose |
| --- | --- |
| `GRAPH_NEIGHBORS` | graph neighborhood metadata reserved for sampler-oriented extensions |
| `GRAPH_HIDDEN_DIM` | hidden dimension for GraphSAGE layers |
| `GRAPH_EMBED_DIM` | final embedding size |
| `GRAPH_NEGATIVE_RATIO` | negatives per positive edge during training |
| `GRAPH_LR` | optimizer learning rate |
| `GRAPH_WEIGHT_DECAY` | optimizer weight decay |
| `GRAPH_DROPOUT` | dropout rate between graph layers |
| `GRAPH_EPOCHS` | number of training epochs |
| `GRAPH_BATCH_SIZE` | training batch-size setting reserved for future sampler variants |
| `TRAINING_POSITIVE_WINDOW_DAYS` | training window setting reserved for time-window extensions |

### Deployment

| Variable | Purpose |
| --- | --- |
| `INGRESS_HOST` | optional ingress host value |
| `ECR_REGISTRY` | container registry namespace |
| `EKS_CLUSTER` | cluster name used by the deployment workflow |
| `CPU_IMAGE` | optional override for API image naming |
| `JOBS_IMAGE` | optional override for jobs image naming |
| `TRAINING_IMAGE` | optional override for training image naming |
| `GPU_NODE_SELECTOR_KEY` | optional GPU scheduling selector key |
| `GPU_NODE_SELECTOR_VALUE` | optional GPU scheduling selector value |
| `GPU_TOLERATION_KEY` | optional GPU toleration key |
| `GPU_TOLERATION_VALUE` | optional GPU toleration value |

## Source Data Expectations

The repository reads from these MongoDB collections:

- `videos`
- `userprofiles`
- `watchvideointeractions`
- `userfollowers`
- `userblocks`

These reads are intentionally narrow and field-specific to keep extraction logic easy to reason about.

## Testing

The included tests focus on:

- feature helper behavior
- response contract shape
- fallback ranking behavior

Run tests with:

```bash
pytest
```

## Operational Strengths

This project is especially strong in environments that need:

- explicit offline and online separation
- versioned artifact promotion
- clean fallbacks for sparse users
- local-first development with cloud-compatible promotion
- a recommendation stack that can evolve toward richer graph learning

## Known Practical Boundaries

- training currently loads the assembled graph in memory
- the batch-size and neighbor settings are present for future sampler-based extensions but are not yet used in a neighbor-loader training loop
- ranking is limited to creators already represented in the active creator feature store

## Author Credits

Destiny Otto

## License

This project is released under the MIT License for open-source use, experimentation, and learning purposes. See [LICENSE](LICENSE).

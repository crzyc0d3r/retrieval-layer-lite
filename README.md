# retrieval-layer-lite

A minimal, runnable implementation of a **standing retrieval layer** — the
architecture that replaces naive one-shot RAG pipelines with a continuously
synced, app-agnostic search service that both chatbots and agents call as a
tool.

## Why

Naive RAG welds retrieval into one app: chunk once, embed once, query the
vector store. That breaks in production on two fronts:

- **Staleness** — vectors reflect the source at indexing time; upstream edits
  go unseen until someone reruns the pipeline.
- **Duplication** — the next app (or agent) rebuilds the same connectors,
  chunking, and embedding from scratch.

A retrieval layer separates **ingestion** (continuous, incremental) from
**query** (hybrid search behind one API), and is owned by no single app. An
agent's search tool and a RAG app's retrieval step become the same query
path into the same synced index. This repo implements that whole loop small
enough to read in one sitting.

Key mechanics demonstrated:

- **Connectors** abstract heterogeneous sources (a markdown folder and a JSON
  "CRM" stand in for Notion/Postgres/Slack integrations).
- **Incremental sync via content hashing** — every chunk carries a sha256;
  a re-sync re-embeds only new/changed chunks and reuses stored vectors
  (run `demo.py` and watch sync #2 embed zero chunks).
- **Stable embeddings** via a fit-free `HashingVectorizer`, so vectors from
  different syncs live in the same space (swap in a neural model for real use).
- **Hybrid search** — dense cosine + BM25, fused with Reciprocal Rank Fusion,
  with light query expansion (suffix stripping) and per-result source
  attribution.
- **One API for every caller** — FastAPI `POST /sync` and `GET /search`.

## Code map

| File | Responsibility |
| --- | --- |
| `connectors.py` | `Connector` interface + `MarkdownFolderConnector` and `JsonConnector` (simulated integrations) |
| `indexer.py` | Ingestion: chunking, content hashing, incremental embed-or-reuse sync, store persistence (`data/`) |
| `search.py` | Query path: tokenization/expansion, BM25, dense cosine, RRF fusion, attributed results |
| `api.py` | FastAPI service exposing `/sync`, `/search`, `/health` |
| `demo.py` | No-server walkthrough: cold sync, no-op incremental sync, hybrid queries |
| `sample_data/` | Source content the connectors pull from (edit a file, re-sync, watch only it re-embed) |

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        N[Markdown notes]
        C[CRM JSON]
    end
    subgraph Ingestion["Ingestion (continuous)"]
        K[Connectors] --> CH[Chunking]
        CH --> H[Content hash]
        H -->|changed / new only| E[Embed]
        H -->|unchanged| R[Reuse stored vector]
    end
    subgraph Store
        V[(Vector store<br/>vectors.npy)]
        M[(Metadata store<br/>chunks.json)]
    end
    subgraph Query["Query path"]
        Q[Query] --> X[Expansion]
        X --> D[Dense cosine]
        X --> B[BM25]
        D --> F[RRF fusion]
        B --> F
        F --> A[Results + source attribution]
    end
    N --> K
    C --> K
    E --> V
    R --> V
    E --> M
    V --> D
    M --> B
    API[/REST API: /sync /search/] --- Ingestion
    API --- Query
    Agent[Agent tool call] --> API
    App[RAG app] --> API
```

## Run it

```bash
pip install -r requirements.txt

# self-contained walkthrough (no server)
python demo.py

# or run the standing service
uvicorn api:app --reload
curl -X POST localhost:8000/sync
curl "localhost:8000/search?q=unhappy+onboarding&k=3"
```

Then edit any file in `sample_data/` and `POST /sync` again — only the
changed chunks are re-embedded.

## Upstream projects

This is a teaching-scale version of what
[Airweave](https://github.com/airweave-ai/airweave) does in production:
50+ source connectors, content-hash incremental sync, hybrid
(dense + BM25) search, and a single search endpoint exposed over both REST
and MCP so agents can treat the entire layer as one tool.

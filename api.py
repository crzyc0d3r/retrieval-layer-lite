"""The retrieval layer's API surface.

The whole point of a standing retrieval layer: it is owned by no single app.
A RAG chatbot, an autonomous agent, or a cron job all hit the same two
endpoints -- POST /sync to refresh the index incrementally and GET /search
to query it. (A production layer would also expose this over MCP so agents
can call it as a tool.)

Run:  uvicorn api:app --reload
"""

from __future__ import annotations

from fastapi import FastAPI, Query

from indexer import sync
from search import SearchEngine

app = FastAPI(title="retrieval-layer-lite")
_engine: SearchEngine | None = None


def _get_engine(refresh: bool = False) -> SearchEngine:
    global _engine
    if _engine is None or refresh:
        _engine = SearchEngine()
    return _engine


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/sync")
def run_sync() -> dict:
    stats = sync()
    _get_engine(refresh=True)
    return stats


@app.get("/search")
def run_search(q: str = Query(..., description="query text"),
               k: int = Query(5, ge=1, le=50)) -> dict:
    return {"query": q, "results": _get_engine().search(q, k=k)}

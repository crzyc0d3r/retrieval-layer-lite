"""Ingestion side of the retrieval layer.

Connectors -> chunking -> content hashing -> incremental embedding -> store.

The key production idea demonstrated here is *incremental sync via content
hashing*: every chunk gets a sha256 of its text, and on each sync only
chunks whose hash changed (or that are new) get re-embedded. Unchanged
chunks reuse their stored vectors; chunks that disappeared upstream are
dropped. Run sync twice in a row and the second pass embeds nothing.

Embeddings use a HashingVectorizer so the vector space is stable across
runs and never needs re-fitting -- exactly what an incremental index needs.
(A real deployment would swap in a neural embedding model here.)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from connectors import Connector, Record, default_connectors

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
CHUNKS_PATH = DATA_DIR / "chunks.json"
VECTORS_PATH = DATA_DIR / "vectors.npy"

N_FEATURES = 4096

_vectorizer = HashingVectorizer(
    n_features=N_FEATURES, alternate_sign=False, norm="l2"
)


def embed(texts: list[str]) -> np.ndarray:
    """Deterministic, fit-free embedding (stable across syncs)."""
    return _vectorizer.transform(texts).toarray()


def chunk_text(text: str, max_chars: int = 400) -> list[str]:
    """Paragraph-based chunking with a max size."""
    chunks: list[str] = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        while len(para) > max_chars:
            cut = para.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            chunks.append(para[:cut].strip())
            para = para[cut:].strip()
        if para:
            chunks.append(para)
    return chunks


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_store() -> tuple[list[dict], np.ndarray]:
    if not CHUNKS_PATH.exists() or not VECTORS_PATH.exists():
        return [], np.zeros((0, N_FEATURES))
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    vectors = np.load(VECTORS_PATH)
    return chunks, vectors


def sync(connectors: list[Connector] | None = None) -> dict:
    """Pull every source, re-embed only what changed, rewrite the store."""
    connectors = connectors or default_connectors()

    records: list[Record] = []
    for connector in connectors:
        records.extend(connector.fetch())

    # build the desired chunk set
    desired: list[dict] = []
    for rec in records:
        for j, piece in enumerate(chunk_text(rec.text)):
            desired.append({
                "id": f"{rec.source}:{rec.id}:{j}",
                "source": rec.source,
                "doc_id": rec.id,
                "title": rec.title,
                "version": rec.version,
                "text": piece,
                "hash": _content_hash(piece),
            })

    old_chunks, old_vectors = load_store()
    old_by_id = {c["id"]: (c, old_vectors[i]) for i, c in enumerate(old_chunks)}

    vectors = np.zeros((len(desired), N_FEATURES))
    to_embed_idx: list[int] = []
    reused = 0
    for i, chunk in enumerate(desired):
        prev = old_by_id.get(chunk["id"])
        if prev is not None and prev[0]["hash"] == chunk["hash"]:
            vectors[i] = prev[1]
            reused += 1
        else:
            to_embed_idx.append(i)

    if to_embed_idx:
        fresh = embed([desired[i]["text"] for i in to_embed_idx])
        for row, i in enumerate(to_embed_idx):
            vectors[i] = fresh[row]

    removed = len(old_by_id) - sum(1 for c in desired if c["id"] in old_by_id)

    DATA_DIR.mkdir(exist_ok=True)
    CHUNKS_PATH.write_text(json.dumps(desired, indent=2), encoding="utf-8")
    np.save(VECTORS_PATH, vectors)

    return {
        "sources": [c.name for c in connectors],
        "documents": len(records),
        "chunks": len(desired),
        "embedded": len(to_embed_idx),
        "reused": reused,
        "removed": max(removed, 0),
    }

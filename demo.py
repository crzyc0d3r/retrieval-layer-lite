"""End-to-end walkthrough without the HTTP server.

Run:  python demo.py
Shows (1) initial sync, (2) a no-op incremental sync where every vector is
reused, and (3) hybrid searches with source attribution -- including the
agent-style loop of refining a query and searching again.
"""

from __future__ import annotations

from indexer import sync
from search import SearchEngine


def show(results: list[dict]) -> None:
    if not results:
        print("  (no results)")
    for r in results:
        snippet = r["text"][:90].replace("\n", " ")
        print(f"  [{r['source']}/{r['document']}] score={r['score']:.4f}  {snippet}...")


def main() -> None:
    print("=== sync #1 (cold start) ===")
    print(sync())

    print("\n=== sync #2 (nothing changed upstream) ===")
    stats = sync()
    print(stats)
    print(f"-> {stats['reused']} vectors reused, {stats['embedded']} re-embedded: "
          "content hashing skips unchanged data.")

    engine = SearchEngine()

    print("\n=== query: 'which accounts are unhappy with onboarding' ===")
    show(engine.search("which accounts are unhappy with onboarding", k=3))

    print("\n=== agent-style refinement: 'incremental sync embeddings stale' ===")
    show(engine.search("incremental sync embeddings stale", k=3))

    print("\nSame index, same query path -- whether the caller is a chatbot, "
          "an agent tool call, or this script.")


if __name__ == "__main__":
    main()

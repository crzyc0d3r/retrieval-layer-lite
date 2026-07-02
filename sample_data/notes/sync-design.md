# Incremental sync design

Every chunk carries a content hash. On each sync the pipeline recomputes the
hash for the current source text and compares it to the stored one. Only new
or changed chunks are re-embedded; unchanged chunks reuse their stored
vectors, and chunks whose source rows disappeared are removed from the index.

This keeps sync cost proportional to the amount of change, not the size of
the corpus, which is what makes continuous ingestion affordable.

Embeddings must live in a stable vector space for reuse to be valid. A
fit-free hashing embedder (or a fixed neural model) guarantees that a chunk
embedded last week is comparable to a chunk embedded today.

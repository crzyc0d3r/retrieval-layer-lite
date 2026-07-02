# RAG architecture notes

Classic retrieval pipelines chunk a knowledge base once, embed the chunks, and
write them to a vector database. At query time the user query is embedded and
matched against the stored vectors, and the retrieved chunks are passed to the
language model as context.

The weakness of the one-shot pipeline is staleness. Embeddings reflect the
source at indexing time, so when a document changes upstream the vectors keep
pointing at old content until someone reruns the whole job.

The second weakness is duplication. Retrieval logic welded into one app has to
be rebuilt for the next app: same connectors, same chunking, same embedding,
written twice.

A standing retrieval layer fixes both by separating ingestion from query and
running ingestion continuously with incremental updates.

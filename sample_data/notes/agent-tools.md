# Agents and retrieval

An agent does not retrieve once at the start of a task. It reasons, decides
it is missing context, calls a search tool, reads the results, and often
searches again with a refined query. Retrieval becomes a tool inside a loop
rather than a fixed first step of a pipeline.

The search tool the agent calls should be the same query path the RAG app
uses: one synced index, one hybrid search endpoint, shared by every caller.
Exposing that endpoint over REST and MCP lets both classic apps and agents
consume the layer without duplicating any ingestion logic.

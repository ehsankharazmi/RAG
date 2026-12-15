# Engineering Document RAG

A Python retrieval-augmented generation (RAG) project for asking questions about engineering PDFs. The ingestion pipeline indexes page text and AI-generated descriptions of technical figures in a local Chroma database. The agent can plan multiple searches and combine the results into an answer with file and page citations.

## Quick start

From the repository root, install dependencies with `uv` and Python 3.13 or newer.

```sh
uv sync
```

Create a `.env` file in the repository root and set `OPENAI_API_KEY`. If you use a custom OpenAI-compatible endpoint, also set `OPENAI_BASE_URL`.

Use the sample PDFs in `docs/` or add your own. The first command builds the index, and the second runs the agent demo.

```sh
uv run python ingestion_pipeline.py
uv run python -m agents.orchestrator
```

To try a different question, edit `query` in `agents/orchestrator.py`.

## MCP server

After indexing the PDFs, configure your MCP client to run `uv run python mcp_server.py` from the repository root using stdio. The server exposes `search_documents` for matching passages and `ask_questions` for answers with citations.

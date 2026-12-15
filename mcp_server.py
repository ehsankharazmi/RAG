import logging
from mcp.server.mcpserver import MCPServer
from retrieval_pipeline import format_context
from agents.orchestrator import build_orchestrator, orchestrated_answer
import config as cf


logging.basicConfig(filename=str(cf.BASE_DIR / "rag.log"), level=logging.INFO,
                    format="%(asctime)s %(message)s")

mcp = MCPServer("engineering-docs")
db, llms, tools_by_name = build_orchestrator()      # built once at startup, not per call

@mcp.tool()
def search_documents(query: str, k: int = cf.TOP_K) -> str:
    """Search the company's engineering PDFs (text and chart descriptions).
    Returns the best matching passages with file name and page."""
    docs = db.as_retriever(search_kwargs={"k": k}).invoke(query)
    return format_context(docs)


@mcp.tool()
def ask_questions(question: str) -> str:
    """Answer a question using the engineering PDFs. Plans the lookups, searches the
    documents, and returns a written answer with citations. Slower and more expensive
    than search_documents; use that instead if you only need the raw passages."""
    return orchestrated_answer(question, llms, tools_by_name)



if __name__ == "__main__":
    mcp.run()                      # stdio transport

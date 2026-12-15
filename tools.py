from langchain_core.tools import tool
from retrieval_pipeline import format_context
import trafilatura
from ddgs import DDGS
import config as cf

def make_tools(db, search_type=cf.SEARCH_TYPE, k=cf.TOP_K, fetch_k=cf.FETCH_K):
    kwargs = {"k": k}
    if search_type == "mmr":
        kwargs["fetch_k"] = fetch_k
    retriever = db.as_retriever(search_type=search_type, search_kwargs=kwargs)

    @tool
    def search_documents(query: str) -> str:
        """Search the company's engineering PDF documents. Use this FIRST for any question."""
        docs = retriever.invoke(query)
        return format_context(docs)

    @tool
    def fetch_url(url: str) -> str:
        """Download a web page and return its main text. Use when the user gives a link."""
        html = trafilatura.fetch_url(url)
        text = trafilatura.extract(html) if html else None
        return (text or "Could not fetch this page.")[:cf.MAX_WEB_CHARS]

    @tool
    def web_search(query: str) -> str:
        """Search the web. Use only if the documents do not contain the answer."""
        hits = DDGS().text(query, max_results=cf.MAX_WEB_SEARCH_RESULTS)
        return "\n\n".join(f"{h['title']}\n{h['href']}\n{h['body']}" for h in hits)

    return [search_documents, fetch_url, web_search]

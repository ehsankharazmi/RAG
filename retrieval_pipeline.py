from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from pathlib import Path
import re, trafilatura
from langchain_core.documents import Document
import config as cf
from llms import make_llm


SYSTEM = (
    "You answer questions about engineering documents using ONLY the context provided. "
    "Cite sources as [1], [2] matching the context labels. "
    "If the context does not contain the answer, say you could not find it in the documents. "
    "Values taken from image descriptions are approximate; say so."
)

def build_pipeline():
    embeddings = OpenAIEmbeddings(
        model = cf.MODELS["embedding"],
        api_key = cf.API_KEY,
        base_url = cf.BASE_URL,
        check_embedding_ctx_length = False,
    )

    db = Chroma(
        collection_name = cf.COLLECTION_NAME,
        embedding_function = embeddings,
        persist_directory = cf.DB_PATH,
    )

    llm = make_llm(cf.MODELS["chat"])

    return db, llm

def format_context(docs):
    parts = []
    for i, d in enumerate(docs, start=1):
        label = f"[{i}] {Path(d.metadata['source']).name}, page {d.metadata['page']} ({d.metadata['type']})"
        parts.append(f"{label}\n{d.page_content}")
    return "\n\n".join(parts)

def build_messages(question, docs):
    user = f"Context:\n{format_context(docs)}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]

def answer(question, retriever, llm):
    docs = retriever.invoke(question) + fetch_web_docs(question)
    response = llm.invoke(build_messages(question, docs))
    return response.content, docs

def debug_retrieval(query, retriever, need_score=False):
    docs = retriever.invoke(query)
    for doc in docs:
        print(
            doc.id,                      # Chroma's ID, e.g. "a1b2c3d4e5f6a7b8:12"
            doc.metadata["chunk_id"],    # the per-file index you stored (12)
            doc.metadata["source"],
            doc.metadata["page"],
            doc.metadata["type"],
        )
        # print(doc.page_content[:300], "\n---")

    if need_score:
        db, _ = build_pipeline()
        results = db.similarity_search_with_score(query, k=cf.TOP_K)
        for doc, score in results:
            print(
                round(score,4),
                doc.id,                      # Chroma's ID, e.g. "a1b2c3d4e5f6a7b8:12"
                doc.metadata["chunk_id"],    # the per-file index you stored (12)
                doc.metadata["source"],
                doc.metadata["page"],
                doc.metadata["type"],
            )
            # print(doc.page_content[:300], "\n---")

def fetch_web_docs(question, max_chars=cf.MAX_WEB_CHARS):
    docs = []
    for url in re.findall(r"https?://\S+", question):
        html = trafilatura.fetch_url(url)
        text = trafilatura.extract(html) if html else None
        if text:
            docs.append(Document(page_content=text[:max_chars],
                                 metadata={"source": url, "page": "web", "type": "web"}))
    return docs

def main():
    # query = "what is the equipment cost for the NOAA proposal?"
    # query = "How to design a plated heat exchanger?"
    query = "This is a website about desing of a ship propeller: https://www.marineinsight.com/design-of-ship-propeller/. can you tell me how I can design a propeller?"
    search_type = cf.SEARCH_TYPE

    db, llm = build_pipeline()
    kwargs = {"k": cf.TOP_K}
    if search_type == "mmr":
        kwargs["fetch_k"] = cf.FETCH_K
    retriever = db.as_retriever(search_type=search_type, search_kwargs=kwargs)
    text, docs = answer(query, retriever, llm)
    print(text)
    print("\nSources:")
    for i, d in enumerate(docs, start=1):
        print(f"[{i}] {d.metadata['source']} p.{d.metadata['page']}")


if __name__ == "__main__":
    main()
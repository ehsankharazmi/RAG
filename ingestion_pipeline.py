from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
import fitz
from pathlib import Path
import base64
import hashlib
from collections import Counter
from openai import OpenAI
from langchain_core.documents import Document
import config as cf

client = OpenAI(api_key=cf.API_KEY, base_url=cf.BASE_URL)

def describe_image(image_bytes, ext, page_text):
    b64 = base64.b64encode(image_bytes).decode()
    prompt = (
        "You are analysing an image from an engineering document.\n"
        "First line: reply exactly 'TECHNICAL' if it is a chart, curve, diagram, "
        "table or drawing with engineering information, otherwise 'DECORATIVE'.\n"
        "If TECHNICAL, continue with: the plot type, axis labels and units, "
        "series/curve names, key values (peaks, intercepts, operating points, "
        "limits), and trends. Mark values read off a curve as approximate.\n\n"
        f"Surrounding page text for context:\n{page_text[:1500]}"
    )
    resp = client.chat.completions.create(
        model=cf.MODELS["vision"],
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/{ext};base64,{b64}"}},
            ],
        }],
    )
    return resp.choices[0].message.content.strip()

def load_single_pdf(pdf_path):
    documents = []
    description_cache = {}   # image hash -> description (or None if decorative)


    with fitz.open(pdf_path) as doc:                # closes the file when done

        # Pass 1: count how often each image appears (finds headers/watermarks)
        hash_counts = Counter()
        for page in doc:
            for img in page.get_images(full=True):
                data = doc.extract_image(img[0])["image"]
                hash_counts[hashlib.md5(data).hexdigest()] += 1


        # Pass 2: build Documents
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text()

            # Step 5a: the page text itself
            if text.strip():
                documents.append(Document(
                    page_content=text,
                    metadata={"source": str(pdf_path), "page": page_num, "type": "text"},
                ))

            # Steps 2-4: images on this page
            for img in page.get_images(full=True):
                info = doc.extract_image(img[0])                       # step 2
                image_bytes, ext = info["image"], info["ext"]

                # step 3: cheap filters
                if info["width"] < cf.MIN_SIZE or info["height"] < cf.MIN_SIZE:
                    continue
                h = hashlib.md5(image_bytes).hexdigest()
                if hash_counts[h] > cf.MAX_REPEATS:
                    continue

                # step 4: describe (cached by hash)
                if h not in description_cache:
                    try:
                        answer = describe_image(image_bytes, ext, text)
                    except Exception as e:
                        print(f"  Vision call failed on page {page_num}: {e}")
                        continue
                    if answer.startswith("DECORATIVE"):
                        description_cache[h] = None
                    else:
                        description_cache[h] = answer.removeprefix("TECHNICAL").strip()

                description = description_cache[h]
                if not description:
                    continue

                # step 5b: the image description as its own Document
                documents.append(Document(
                    page_content=description,
                    metadata={"source": str(pdf_path), "page": page_num,
                              "type": "image_description"},
                ))



    return documents

def split_documents(documents, chunk_size=cf.CHUNK_SIZE, chunk_overlap=cf.CHUNK_OVERLAP):
    """Split documents into smaller chunks with overlap"""
    print("Splitting documents into chunks...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    ## Split only the text documents and keep image descriptions whole
    text_docs = [d for d in documents if d.metadata["type"] == "text"]
    image_docs = [d for d in documents if d.metadata["type"] == "image_description"]

    chunks = text_splitter.split_documents(text_docs) + image_docs

    # print(Counter(c.metadata["type"] for c in chunks))
    # lengths = [len(c.page_content) for c in chunks]
    # print(f"min={min(lengths)} max={max(lengths)} avg={sum(lengths)//len(lengths)}")

    # if chunks:
    
    #     for i, chunk in enumerate(chunks[:5]):
    #         print(f"\n--- Chunk {i+1} ---")
    #         print(f"Source: {chunk.metadata['source']}")
    #         print(f"Length: {len(chunk.page_content)} characters")
    #         print(f"Content:")
    #         print(chunk.page_content)
    #         print("-" * 50)
        
    #     if len(chunks) > 5:
    #         print(f"\n... and {len(chunks) - 5} more chunks")
    
    return chunks

def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def create_vector_store(embeddings, persist_directory=cf.DB_PATH):
    vectorstore = Chroma(
        collection_name=cf.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )
    return vectorstore

def is_ingested(vectorstore, fhash):
    res = vectorstore.get(where={"file_hash": fhash}, limit=1)
    return len(res["ids"]) > 0

def ingest(vectorstore, docs_path):
    for pdf_path in sorted(Path(docs_path).glob("*.pdf")):
        fhash = file_sha256(pdf_path)

        if is_ingested(vectorstore, fhash):
            print(f"Skipping {pdf_path.name} (already ingested)")
            continue


        documents = load_single_pdf(pdf_path)                 # vision cost happens here
        chunks = split_documents(documents, chunk_size=cf.CHUNK_SIZE, chunk_overlap=cf.CHUNK_OVERLAP)
        for i, chunk in enumerate(chunks):
            chunk.metadata["file_hash"] = fhash
            chunk.metadata["chunk_id"] = i
        ids = [f"{fhash[:16]}:{i}" for i in range(len(chunks))]

        vectorstore.delete(where={"source": str(pdf_path)})   # file changed: remove old chunks
        vectorstore.add_documents(chunks, ids=ids)

def main():

    embeddings = OpenAIEmbeddings(
        model=cf.MODELS["embedding"],
        api_key=cf.API_KEY,
        base_url=cf.BASE_URL,
        check_embedding_ctx_length=False,
    )
    vectorstore = create_vector_store(embeddings)
    ingest(vectorstore, docs_path=cf.DOCS_PATH)

    print("Ingestion complete.")


if __name__ == "__main__":
    main()
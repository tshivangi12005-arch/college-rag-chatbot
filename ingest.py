"""STEP 1 - INGESTION: documents -> chunks -> embeddings -> vector DB.

Run once (and again whenever the documents change):
    uv run python ingest.py
"""
from pathlib import Path

import chromadb
from pypdf import PdfReader

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DATA_DIR,
    DB_DIR,
    embed_fn,
)


# ---------- 1. LOAD ----------
def load_documents() -> list[dict]:
    """Read every .txt / .md / .pdf file from the data folder."""
    docs = []
    for path in sorted(Path(DATA_DIR).glob("*")):
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8")
        elif suffix == ".pdf":
            reader = PdfReader(path)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            continue
        docs.append({"source": path.name, "text": text})
        print(f"Loaded {path.name} ({len(text)} characters)")
    return docs


# ---------- 2. CHUNK ----------
def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Slide a window over the text. Overlap keeps sentences from being cut off."""
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start : start + size].strip()
        if chunk:
            chunks.append(chunk)
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


# ---------- 3. EMBED + 4. STORE ----------
def main() -> None:
    docs = load_documents()
    if not docs:
        print(f"No documents found in '{DATA_DIR}/'. Add some .txt, .md or .pdf files.")
        return

    ids, texts, metadatas = [], [], []
    for doc in docs:
        for i, chunk in enumerate(chunk_text(doc["text"], CHUNK_SIZE, CHUNK_OVERLAP)):
            ids.append(f"{doc['source']}-{i}")
            texts.append(chunk)
            metadatas.append({"source": doc["source"], "chunk": i})
    print(f"Created {len(texts)} chunks")

    # Each chunk becomes a vector (a list of 384 numbers)
    embeddings = embed_fn(texts)
    print(f"Embedded chunks. Vector size = {len(embeddings[0])}")

    # Save in the vector database (cosine similarity = compare direction of vectors)
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)  # start fresh every run
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,  # we compute embeddings ourselves, so it's visible
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
    print(f"Stored {collection.count()} chunks in '{DB_DIR}/'. Ingestion done!")


if __name__ == "__main__":
    main()

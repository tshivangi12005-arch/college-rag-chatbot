"""STEP 2 - RETRIEVAL + GENERATION: the heart of RAG.

Test it from the terminal:
    uv run python rag.py
"""
import os

import chromadb
from dotenv import load_dotenv
from groq import Groq

from config import COLLECTION_NAME, DB_DIR, LLM_MODEL, TOP_K, embed_fn

load_dotenv()
llm = Groq(api_key=os.environ.get("GROQ_API_KEY"))
collection = chromadb.PersistentClient(path=DB_DIR).get_collection(
    COLLECTION_NAME, embedding_function=None
)


# ---------- RETRIEVE ----------
def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    """Embed the question, then find the k most similar chunks."""
    query_vector = embed_fn([question])
    result = collection.query(query_embeddings=query_vector, n_results=k)
    return [
        {
            "text": text,
            "source": meta["source"],
            "score": round(1 - dist, 3),  # cosine distance -> similarity (higher = closer)
        }
        for text, meta, dist in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


# ---------- AUGMENT ----------
def build_prompt(question: str, chunks: list[dict]) -> str:
    """Paste the retrieved chunks into the prompt as context."""
    context = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)
    return f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the documents."

CONTEXT:
{context}

QUESTION: {question}"""


# ---------- GENERATE ----------
def ask_llm(prompt: str) -> str:
    response = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content


def answer_with_rag(question: str, k: int = TOP_K) -> dict:
    chunks = retrieve(question, k)
    prompt = build_prompt(question, chunks)
    return {"answer": ask_llm(prompt), "chunks": chunks}


def answer_without_rag(question: str) -> dict:
    """Plain LLM, no documents. Used to show hallucination."""
    return {"answer": ask_llm(question), "chunks": []}


if __name__ == "__main__":
    while True:
        q = input("\nAsk a question (or 'quit'): ").strip()
        if q.lower() in {"quit", "exit", ""}:
            break
        result = answer_with_rag(q)
        print("\n--- Retrieved chunks ---")
        for c in result["chunks"]:
            print(f"({c['score']}) [{c['source']}] {c['text'][:80]}...")
        print("\n--- Answer ---")
        print(result["answer"])

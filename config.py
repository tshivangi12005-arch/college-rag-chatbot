"""Shared settings. Every knob you can tune in RAG lives here."""
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

# --- Ingestion ---
DATA_DIR = "data"          # where your documents live
DB_DIR = "chroma_db"       # where the vector database is saved on disk
COLLECTION_NAME = "college_docs"
CHUNK_SIZE = 500           # characters per chunk
CHUNK_OVERLAP = 100        # characters shared between neighbouring chunks

# --- Retrieval ---
TOP_K = 3                  # how many chunks we hand to the LLM

# --- Generation ---
LLM_MODEL = "openai/gpt-oss-120b"

# Embedding model: turns text into a vector (list of numbers).
# Runs locally (all-MiniLM-L6-v2, 384 dimensions). No API key needed.
embed_fn = DefaultEmbeddingFunction()

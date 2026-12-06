# College RAG Chatbot (Workshop)

A minimal Retrieval-Augmented Generation (RAG) chatbot built for teaching.

Students can ask questions about a fictional college (Sunrise Institute of Technology) and see how RAG prevents hallucination.

## Features

- Document ingestion (`.md`, `.txt`, `.pdf`)
- Chunking + local embeddings (all-MiniLM-L6-v2)
- ChromaDB vector store
- Groq LLM (Llama 3.3 70B)
- Streamlit chat UI with toggle to turn RAG on/off
- Side-by-side comparison of RAG vs plain LLM

## Project Structure

```
rag-live/
├── data/                     # Put your documents here
│   ├── college_handbook.md
│   └── placement_policy.md
├── config.py                 # All tunable settings
├── ingest.py                 # Step 1: Load → Chunk → Embed → Store
├── rag.py                    # Step 2: Retrieve + Generate
├── app.py                    # Step 3: Streamlit UI
├── .env                      # GROQ_API_KEY (never commit this)
├── .gitignore
└── pyproject.toml
```

## Setup (Windows / PowerShell)

```powershell
# 1. Create project
uv init rag-live
cd rag-live
Remove-Item main.py -ErrorAction SilentlyContinue

# 2. Install dependencies
uv add chromadb groq pypdf python-dotenv streamlit

# 3. Create required files
New-Item -ItemType Directory -Path data -Force
New-Item -ItemType File -Path config.py, ingest.py, rag.py, app.py, .env -Force

# 4. Git ignore secrets & database
Add-Content .gitignore ".env"
Add-Content .gitignore "chroma_db/"
Add-Content .gitignore "__pycache__/"
Add-Content .gitignore "*.pyc"
```

Copy the code into the respective files and place the two markdown files inside the `data/` folder.

## Add your Groq API Key

Create / edit `.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get a free key → https://console.groq.com

## Run the Project

```powershell
# 1. Ingest documents (creates the vector database)
uv run python ingest.py

# 2. (Optional) Test in terminal
uv run python rag.py

# 3. Launch the chat UI
uv run streamlit run app.py
```

## How to Experiment

1. Ask a question **with RAG turned on** → accurate answer grounded in the documents.
2. Turn **RAG off** and ask the same question → the model starts hallucinating.
3. Change `top_k` in the sidebar to see how many chunks are retrieved.
4. Edit the markdown files in `data/` and re-run `ingest.py` to update the knowledge base.

## Requirements

- Python ≥ 3.10
- [uv](https://github.com/astral-sh/uv) package manager
- Groq API key (free tier is enough)

## License

MIT – feel free to use this for teaching / workshops.

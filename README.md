# RAG Chatbot with LangChain

A FastAPI service that answers questions from your own documents and shows which sources it used. I built it while learning RAG in an AI Engineering bootcamp, starting from the course code.

## Features

- Loads PDF, DOCX, TXT, Markdown files and web pages
- Stores embeddings in ChromaDB
- Reranks retrieved chunks with a cross-encoder
- Streams answers with numbered citations and a source list
- Says "I don't know" when no close match is found
- Blocks some common prompt-injection phrases
- Tracks estimated token usage and cost

## How it works

Load → split into chunks → embed → store in ChromaDB → retrieve 20 chunks → rerank → LLM answer

## Tech stack

Python, FastAPI, LangChain, ChromaDB, Sentence Transformers (`all-MiniLM-L6-v2`), BGE reranker (`bge-reranker-base`), Together AI (`openai/gpt-oss-20b`), SQLite

## Setup (Windows PowerShell)

Needs Python 3.10+ and a [Together AI](https://together.ai) API key.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file:

```
TOGETHER_API_KEY=your_key_here
```

Run:

```powershell
uvicorn main:app --reload
```

Open http://localhost:8000/docs. The first start downloads the models, so it takes longer.

## API

| Method | Endpoint | Body |
|---|---|---|
| POST | `/ingest` | `{"source": "path or URL"}` |
| POST | `/ask` | `{"question": "...", "top_k": 5}` |
| GET | `/usage` | none |

## Limitations

- No login. `/ingest` can read local files, so do not expose it publicly.
- Prompt-injection check is basic pattern matching.
- Token counts and cost are estimates.

## Author

Mohammad Sohail, B.Tech CSE (AI/ML)

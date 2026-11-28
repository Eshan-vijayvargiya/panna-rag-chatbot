# Panna: Chat with your PDFs, fully offline

**Panna** (Hindi for *page*) is a local RAG (Retrieval-Augmented Generation) chatbot. Upload PDFs, ask questions in plain English, and get answers that cite the exact **document and page number** they came from.

Everything runs on your own machine. The LLM, embeddings, vector search and database are all local, so no paid API is needed and no data leaves your laptop.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688) ![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B) ![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C) ![Ollama](https://img.shields.io/badge/Ollama-Llama%203.2-black) ![FAISS](https://img.shields.io/badge/FAISS-vector%20search-orange) ![MySQL](https://img.shields.io/badge/MySQL-storage-4479A1)

**Live demo:** [eshan-panna.streamlit.app](https://eshan-panna.streamlit.app) (cloud version in [`cloud/`](cloud/): same answer and citation rules, with a hosted model on Groq instead of Ollama because free hosts can't run local models)

<!-- Screenshot: run the app, take a screenshot, save it as docs/screenshot.png, then uncomment the next line -->
<!-- ![Panna screenshot](docs/screenshot.png) -->

---

## Features

- **Page-accurate citations.** Each PDF page becomes one chunk, so every answer shows sources like `[1] report.pdf, Page 12`. Hover a `[1]` marker in the UI to see its source.
- **Structured JSON answers.** The LLM must reply in a fixed JSON format, which is checked with Pydantic. If the JSON is broken, the app retries once, then shows a safe fallback message instead of crashing.
- **No made-up sources.** Citations that point to text that wasn't actually retrieved are removed. Document names and page numbers always come from the app's own data, never from the LLM.
- **Follow-up questions.** The chatbot remembers the previous question and answer. It rewrites follow-ups like *"and what about carry-over?"* into a full question before searching.
- **Two storage modes.** Mode A keeps the chunk text inside FAISS. Mode B keeps the text in MySQL, and FAISS stores only vectors and chunk IDs.
- **Speed tracking.** The response time of every answer is logged. `benchmark.py` compares a small, fast model with a larger baseline model.

## How it works

```mermaid
flowchart LR
    subgraph Ingest
        A[Upload PDF] --> B[Split: 1 chunk per page]
        B --> C[Embed with mxbai-embed-large]
        C --> D[(FAISS index)]
        B --> E[(MySQL: documents, chunks)]
    end
    subgraph Ask
        Q[Question] --> R{Follow-up?}
        R -- yes --> S[Rewrite with chat history]
        R -- no --> T[Embed question]
        S --> T
        T --> U[FAISS: top 5 pages]
        U --> V[Llama 3.2 via Ollama: JSON answer]
        V --> W[Validate JSON + check citations]
        W --> X[Answer + sources in UI]
        W --> Y[(MySQL: chat history)]
    end
```

## Tech stack

| Layer | Tool |
|---|---|
| Backend API | FastAPI + Uvicorn (port 8001) |
| Frontend | Streamlit (port 8501) |
| RAG pipeline | LangChain |
| LLM | Llama 3.2 1B (answers), Llama 3.2 3B (baseline for comparison), both via Ollama |
| Embeddings | mxbai-embed-large via Ollama |
| Vector search | FAISS |
| Database | MySQL (documents, chunks, conversations, messages) |
| PDF reading | pypdf |

## Results

Changing from fixed-size chunks to one chunk per page made citations accurate and the index much smaller:

| PDF | Pages | Chunks before | Chunks after | Wrong "page 0" citations before | After |
|---|---|---|---|---|---|
| Fitness supplement study | 15 | 73 | **15** | 5 | **0** |
| Supplement intake study | 11 | 47 | **11** | 4 | **0** |

Run `python benchmark.py` (with the API running) to compare the two models. It writes the results to `results/`.

## Run it yourself (Windows)

**You need:** Python 3.10+, [Ollama](https://ollama.com), and MySQL.

```bash
# 1. Get the code
git clone https://github.com/Eshan-vijayvargiya/panna-rag-chatbot.git
cd panna-rag-chatbot

# 2. Install packages
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 3. Download the local models
ollama pull llama3.2:1b
ollama pull llama3.2
ollama pull mxbai-embed-large

# 4. Settings: copy the example, then put your MySQL password in .env
copy .env.example .env
```

Create the database once in MySQL:

```sql
CREATE DATABASE chatbotdb;
```

Then start both parts. Each needs its own terminal, and both keep running:

```bash
python run_api.py   # backend  -> http://127.0.0.1:8001  (API docs at /docs)
python run_ui.py    # chatbot  -> http://localhost:8501
```

Upload a PDF in the sidebar, click **Ingest**, and start asking questions.

## API endpoints

| Method | Endpoint | What it does |
|---|---|---|
| POST | `/documents/upload` | Upload and index one PDF (optional page offset) |
| POST | `/documents/reindex` | Rebuild the index from all uploaded PDFs |
| GET | `/documents/db-check` | Check that page numbers are stored correctly |
| POST | `/conversations` | Start a new conversation |
| POST | `/ask` | Ask a question and get a JSON answer with citations |
| GET | `/config` | Show the models and settings in use |

## Project structure

```
panna-rag-chatbot/
├── app/
│   ├── main.py              # FastAPI app: creates tables, loads FAISS on startup
│   ├── schemas.py           # Pydantic models for requests and answers
│   ├── core/                # settings (.env), MySQL connection, LLM + embeddings
│   ├── routers/             # /documents and /ask endpoints
│   └── services/            # ingestion, retrieval + answering, FAISS index
├── frontend/app.py          # Streamlit chat UI
├── run_api.py               # start the backend
├── run_ui.py                # start the UI
├── reingest.py              # re-index every PDF from the command line
├── benchmark.py             # fast vs baseline model speed test
├── requirements.txt
└── .env.example             # copy to .env and fill in your settings
```

## What I'd improve next

- `mxbai-embed-large` only reads about the first 512 tokens of a chunk, and a full page is longer. Splitting long pages, or switching to an embedding model with a longer context, should improve search near the bottom of pages.
- Add an evaluation set of questions with known answers to measure accuracy, not just speed.
- Package everything with Docker so it runs with one command.

---

Built by **Eshan Vijayvargiya**: [LinkedIn](https://www.linkedin.com/in/eshan-vijayvargiya-724584404/)

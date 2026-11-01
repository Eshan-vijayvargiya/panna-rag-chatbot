"""
FastAPI backend entry point.

Run with run_api.py (press Run), or:  uvicorn app.main:app --reload
Serves on http://127.0.0.1:8001  (interactive docs at /docs).

On startup (lifespan):
  1. init_db()      -> create MySQL tables if missing
  2. load_index()   -> load the FAISS index from disk into memory (once)
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.database import init_db
from app.services import vector_store
from app.routers import documents, chat


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()                 # 1. ensure MySQL tables exist
    vector_store.load_index() # 2. load FAISS index into memory (if any)
    yield


app = FastAPI(title="PDF Chatbot API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router)
app.include_router(chat.router)


@app.get("/")
def root():
    return {"status": "ok", "service": "PDF Chatbot API"}

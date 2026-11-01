"""
FAISS vector store — loaded into memory ONCE at startup and kept there.

Lifecycle:
  - On backend startup, main.py calls load_index() -> reads the index from
    disk (if it exists) into the module-level _store, held in RAM.
  - search() uses that in-memory _store (no disk read per request).
  - add_documents() (ingestion) updates _store in memory AND saves to disk,
    so the new vectors are immediately searchable without a restart.
  - CEC-2: delete_where() removes the old vectors of a re-ingested file and
    reset_index() wipes everything before a full re-ingest (Task 1).

The index files on disk live at settings.faiss_index_dir:
    index.faiss  (the vectors, binary)
    index.pkl    (id -> chunk mapping / docstore)
"""
import os
import shutil
from typing import Callable, List, Optional
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from app.core.config import settings
from app.core.llm import embeddings

_DIR = settings.faiss_index_dir

# the single in-memory index, shared across all requests
_store: Optional[FAISS] = None


def index_exists() -> bool:
    return os.path.exists(os.path.join(_DIR, "index.faiss"))


def load_index() -> None:
    """
    Called ONCE at startup (from main.py lifespan).
    Loads the saved index from disk into memory, or leaves it as None
    if no index has been created yet (fresh install, nothing ingested).
    """
    global _store
    if index_exists():
        _store = FAISS.load_local(
            _DIR, embeddings, allow_dangerous_deserialization=True
        )
        print(f"[FAISS] index loaded into memory from {_DIR}")
    else:
        _store = None
        print("[FAISS] no index yet — will be created on first ingest")


def add_documents(docs: List[Document]) -> None:
    """
    Ingestion: embed + add to the in-memory index (create it if needed),
    then persist to disk. The updated index stays in memory, so new vectors
    are searchable immediately — no restart required.
    """
    global _store
    if not docs:
        return
    if _store is None:
        _store = FAISS.from_documents(docs, embeddings)   # create + embed
    else:
        _store.add_documents(docs)                        # embed + append
    os.makedirs(_DIR, exist_ok=True)
    _store.save_local(_DIR)                               # persist to disk


def all_documents() -> List[Document]:
    """CEC-2: every chunk stored in FAISS (used to delete old copies and to check page numbers)."""
    if _store is None:
        return []
    return [_store.docstore.search(doc_id) for doc_id in _store.index_to_docstore_id.values()]


def delete_where(match: Callable[[dict], bool]) -> int:
    """CEC-2 Task 1: delete every chunk whose metadata matches (e.g. the old copy of a re-uploaded PDF).
    Returns how many vectors were removed."""
    if _store is None:
        return 0
    ids = [doc_id for doc_id in _store.index_to_docstore_id.values()
           if match(_store.docstore.search(doc_id).metadata)]
    if ids:
        _store.delete(ids=ids)
        _store.save_local(_DIR)
    return len(ids)


def reset_index() -> None:
    """CEC-2 Task 1: wipe the whole index (memory + disk) before re-ingesting everything."""
    global _store
    _store = None
    if os.path.isdir(_DIR):
        shutil.rmtree(_DIR)


def search(query: str, k: int = None) -> List[Document]:
    """Embed the query and return the k nearest chunk Documents (from RAM)."""
    k = k or settings.top_k
    if _store is None or _store.index.ntotal == 0:
        return []          # nothing ingested yet
    return _store.similarity_search(query, k=k)

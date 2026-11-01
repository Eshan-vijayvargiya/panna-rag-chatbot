"""
INGESTION — CEC-2 version (page-based chunks with real page numbers).

Task 4: ONE chunk per page (pypdf). Empty / image-only pages are skipped.
        Optional: pages longer than MAX_PAGE_CHARS are split, and every piece keeps
        the same page number, so a chunk never mixes text from two pages.
Task 1: page_number = page_index + 1 + page_offset   (1-based, never 0)
        stored next to doc_name in FAISS metadata AND in MySQL chunks.page_number.
        Re-uploading a file replaces its old chunks; reindex_all() re-ingests every
        PDF so old 0-based records disappear.

Mode A:  page -> embed -> FAISS (text stored IN faiss)
         FAISS metadata per chunk: {doc_name, page_number}
         MySQL 'documents' logs which file was ingested. 'chunks' stays empty.

Mode B:  page -> store raw text in MySQL 'chunks' (filename, page_number) -> get chunk_id
         -> embed -> FAISS stores vector + {chunk_id, doc_name, page_number}.
         MySQL 'documents' also logs the file.
"""
import json
import os
from typing import List, Optional, Tuple

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.core.config import settings
from app.core.database import get_connection
from app.services import vector_store

UPLOAD_DIR = "data/uploads"
PAGE_OFFSETS_FILE = "data/page_offsets.json"   # remembers the offset used for each file


def save_upload(file_bytes: bytes, filename: str) -> str:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    path = os.path.join(UPLOAD_DIR, filename)
    with open(path, "wb") as f:
        f.write(file_bytes)
    return path


def _log_document(filename: str, num_chunks: int) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO documents (filename, num_chunks, storage_mode) VALUES (%s, %s, %s)",
        (filename, num_chunks, settings.storage_mode.upper()),
    )
    conn.commit()
    doc_id = cur.lastrowid
    cur.close()
    conn.close()
    return doc_id


def _save_chunk_text(document_id: int, filename: str, page: int, text: str) -> int:
    """Mode B only: store raw chunk text in MySQL, return its chunk_id."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO chunks (document_id, filename, page_number, chunk_text) "
        "VALUES (%s, %s, %s, %s)",
        (document_id, filename, page, text),
    )
    conn.commit()
    chunk_id = cur.lastrowid
    cur.close()
    conn.close()
    return chunk_id


# ---------------- Task 1: page numbers ----------------
def compute_page_number(page_index: int, page_offset: int = 0) -> int:
    """0-based PDF index -> real page number. page_offset shifts it
    (e.g. -2 when the PDF has 2 cover pages before printed page 1)."""
    return page_index + 1 + page_offset


def _load_offsets() -> dict:
    if os.path.exists(PAGE_OFFSETS_FILE):
        with open(PAGE_OFFSETS_FILE) as f:
            return json.load(f)
    return {}


def _save_offset(filename: str, page_offset: int) -> None:
    offsets = _load_offsets()
    offsets[filename] = page_offset
    with open(PAGE_OFFSETS_FILE, "w") as f:
        json.dump(offsets, f, indent=2)


# ---------------- Task 4: page-based chunking ----------------
def _split_long_page(text: str) -> List[str]:
    """Optional: split one very long page into pieces (they all keep the page number)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.max_page_chars,
        chunk_overlap=settings.chunk_overlap,
    )
    return splitter.split_text(text)


def page_chunks(file_path: str, filename: str, page_offset: int = 0) -> Tuple[List[Document], dict]:
    """One chunk per non-empty page, each tagged with doc_name + 1-based page_number."""
    reader = PdfReader(file_path)
    chunks, empty_pages, front_matter = [], [], []

    for page_index, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if not text:                                     # blank / image-only page
            empty_pages.append(page_index + 1)
            continue

        page_number = compute_page_number(page_index, page_offset)
        if page_number < 1:                              # cover pages before printed page 1
            front_matter.append(page_index + 1)
            continue

        too_long = settings.max_page_chars and len(text) > settings.max_page_chars
        for piece in (_split_long_page(text) if too_long else [text]):
            chunks.append(Document(
                page_content=piece,
                metadata={"doc_name": filename, "page_number": page_number},
            ))

    numbers = [c.metadata["page_number"] for c in chunks]
    stats = {
        "total_pages": len(reader.pages),
        "non_empty_pages": len(reader.pages) - len(empty_pages) - len(front_matter),
        "empty_pages_skipped": empty_pages,
        "front_matter_skipped": front_matter,
        "page_offset": page_offset,
        "first_page_number": min(numbers) if numbers else None,
        "last_page_number": max(numbers) if numbers else None,
    }
    return chunks, stats


# ---------------- replace old copies ----------------
def _remove_old_copy(filename: str) -> None:
    """Delete a file's previous chunks (MySQL + FAISS) so re-ingesting replaces them."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT chunk_id FROM chunks WHERE filename = %s", (filename,))
    old_ids = {r[0] for r in cur.fetchall()}
    cur.execute("DELETE FROM chunks WHERE filename = %s", (filename,))
    cur.execute("DELETE FROM documents WHERE filename = %s", (filename,))
    conn.commit()
    cur.close()
    conn.close()

    vector_store.delete_where(lambda m: m.get("doc_name") == filename
                              or m.get("filename") == filename          # old Mode A metadata
                              or m.get("chunk_id") in old_ids)          # old Mode B metadata


# ---------------- main ingest ----------------
def ingest_pdf(file_path: str, filename: str, page_offset: Optional[int] = None) -> dict:
    mode = settings.storage_mode.upper()
    if page_offset is None:
        page_offset = _load_offsets().get(filename, settings.page_offset)

    # 1) LOAD + CHUNK: one chunk per page, real page numbers (Tasks 1 + 4)
    chunks, stats = page_chunks(file_path, filename, page_offset)

    # 2) remove the old copy of this file (old 0-based rows/vectors)
    _remove_old_copy(filename)

    # 3) log the document first (so chunks can reference document_id in B)
    document_id = _log_document(filename, len(chunks))

    # 4) build FAISS Documents (metadata differs by mode)
    faiss_docs = []
    for ch in chunks:
        meta = ch.metadata                                   # {doc_name, page_number}
        if mode == "B":
            # raw text -> MySQL; FAISS keeps vector + chunk_id (+ doc_name/page_number)
            chunk_id = _save_chunk_text(document_id, filename, meta["page_number"], ch.page_content)
            faiss_docs.append(Document(
                page_content=ch.page_content,
                metadata={"chunk_id": chunk_id, **meta},
            ))
        else:  # mode A — text lives in FAISS
            faiss_docs.append(Document(page_content=ch.page_content, metadata=dict(meta)))

    # 5) EMBED + STORE in FAISS + persist to disk
    vector_store.add_documents(faiss_docs)
    _save_offset(filename, page_offset)

    return {
        "status": "ok",
        "filename": filename,
        "chunks": len(faiss_docs),
        "document_id": document_id,
        "storage_mode": mode,
        **stats,
    }


def reindex_all() -> List[dict]:
    """Task 1: wipe FAISS + MySQL chunk/document rows, then re-ingest every PDF in data/uploads.
    Conversations and messages are kept."""
    vector_store.reset_index()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM chunks")
    cur.execute("DELETE FROM documents")
    conn.commit()
    cur.close()
    conn.close()

    results = []
    if os.path.isdir(UPLOAD_DIR):
        for name in sorted(os.listdir(UPLOAD_DIR)):
            if name.lower().endswith(".pdf"):
                results.append(ingest_pdf(os.path.join(UPLOAD_DIR, name), name))
    return results


def db_check() -> dict:
    """Acceptance check for Tasks 1 + 4: no page 0 anywhere, and chunks == non-empty pages."""
    faiss_pages = [d.metadata.get("page_number") for d in vector_store.all_documents()]

    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT filename, COUNT(*), MIN(page_number), SUM(page_number = 0) "
                "FROM chunks GROUP BY filename")
    mysql_rows = {r[0]: (int(r[1]), r[2], int(r[3] or 0)) for r in cur.fetchall()}
    cur.close()
    conn.close()

    documents = []
    offsets = _load_offsets()
    for name in sorted(offsets):
        path = os.path.join(UPLOAD_DIR, name)
        if not os.path.exists(path):
            continue
        _, stats = page_chunks(path, name, offsets[name])
        in_faiss = [d.metadata.get("page_number") for d in vector_store.all_documents()
                    if d.metadata.get("doc_name") == name]
        documents.append({
            "doc_name": name,
            "non_empty_pages": stats["non_empty_pages"],
            "chunks_in_faiss": len(in_faiss),
            "chunks_in_mysql": mysql_rows.get(name, (0, None, 0))[0],
            "page_numbers": sorted(set(p for p in in_faiss if p is not None)),
        })

    return {
        "storage_mode": settings.storage_mode.upper(),
        "faiss_chunks": len(faiss_pages),
        "faiss_min_page_number": min([p for p in faiss_pages if p is not None], default=None),
        "faiss_page_zero_count": sum(1 for p in faiss_pages if p == 0),
        "faiss_chunks_without_page_number": sum(1 for p in faiss_pages if p is None),
        "mysql_chunks": sum(v[0] for v in mysql_rows.values()),
        "mysql_min_page_number": min([v[1] for v in mysql_rows.values()], default=None),
        "mysql_page_zero_count": sum(v[2] for v in mysql_rows.values()),
        "documents": documents,
    }

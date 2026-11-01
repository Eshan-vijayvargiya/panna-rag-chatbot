"""Ingestion endpoints — called by the Streamlit sidebar."""
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from app.schemas import DBCheckResponse, UploadResponse
from app.services import ingest_service

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("/upload", response_model=UploadResponse)
def upload(file: UploadFile = File(...), page_offset: Optional[str] = Form(None)):
    """Upload + ingest one PDF page by page. page_offset is optional (empty = PAGE_OFFSET from .env)."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    try:
        offset = int(page_offset) if page_offset not in (None, "") else None
    except ValueError:
        raise HTTPException(status_code=400, detail="page_offset must be a whole number, e.g. 0 or -2.")
    try:
        data = file.file.read()
        path = ingest_service.save_upload(data, file.filename)
        return ingest_service.ingest_pdf(path, file.filename, offset)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")


@router.post("/reindex", response_model=List[UploadResponse])
def reindex():
    """CEC-2 Task 1: wipe old chunks (0-based pages) and re-ingest every PDF in data/uploads."""
    try:
        return ingest_service.reindex_all()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Re-index failed: {e}")


@router.get("/db-check", response_model=DBCheckResponse)
def db_check():
    """CEC-2 acceptance check: smallest page number, page-0 count, chunks vs non-empty pages."""
    return ingest_service.db_check()

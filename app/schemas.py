"""Pydantic models for the API's JSON in/out (+ the JSON the LLM must return, CEC-2 Task 2)."""
from pydantic import BaseModel, Field
from typing import List, Optional


# ---------------- CEC-2 Task 2: what the LLM must return ----------------
class LLMCitation(BaseModel):
    """One citation as written by the LLM (checked against the retrieved chunks before use)."""
    id: int
    doc_name: Optional[str] = None
    page_number: Optional[int] = None


class LLMAnswer(BaseModel):
    """The LLM's raw JSON. If the reply can't be parsed into this, we retry, then fall back."""
    answer: str
    citations: List[LLMCitation] = []


class Citation(BaseModel):
    """A verified citation: always points to a chunk that was really retrieved."""
    id: int
    doc_name: str
    page_number: int = Field(..., ge=1)


# ---------------- /ask ----------------
class AskRequest(BaseModel):
    question: str
    conversation_id: int
    model: Optional[str] = None     # optional: CHAT_MODEL or BASELINE_CHAT_MODEL (default CHAT_MODEL)


class AskResponse(BaseModel):
    answer: str                                  # text with [1], [2] citation tags
    citations: List[Citation] = []               # [{id, doc_name, page_number}]
    conversation_id: int
    model: Optional[str] = None                  # Task 3: which model answered
    latency_ms: Optional[float] = None           # Task 3: total time for this answer
    llm_ms: Optional[float] = None               # time spent in the LLM only
    json_attempts: int = 0                       # 1 = valid first time, 2 = needed the retry


# ---------------- /documents ----------------
class UploadResponse(BaseModel):
    status: str
    filename: str
    chunks: int
    document_id: int
    storage_mode: str
    total_pages: int = 0
    non_empty_pages: int = 0
    empty_pages_skipped: List[int] = []
    front_matter_skipped: List[int] = []
    page_offset: int = 0
    first_page_number: Optional[int] = None
    last_page_number: Optional[int] = None


class DocumentCheck(BaseModel):
    doc_name: str
    non_empty_pages: int
    chunks_in_faiss: int
    chunks_in_mysql: int
    page_numbers: List[int]


class DBCheckResponse(BaseModel):
    storage_mode: str
    faiss_chunks: int
    faiss_min_page_number: Optional[int]
    faiss_page_zero_count: int
    faiss_chunks_without_page_number: int
    mysql_chunks: int
    mysql_min_page_number: Optional[int]
    mysql_page_zero_count: int
    documents: List[DocumentCheck]


class NewConversationResponse(BaseModel):
    conversation_id: int


class ConfigResponse(BaseModel):
    chat_model: str
    baseline_chat_model: str
    embed_model: str
    storage_mode: str
    page_offset: int
    top_k: int

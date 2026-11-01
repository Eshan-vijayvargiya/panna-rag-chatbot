"""Conversation + ask endpoints."""
from fastapi import APIRouter, HTTPException
from app.core.config import settings
from app.schemas import AskRequest, AskResponse, ConfigResponse, NewConversationResponse
from app.services import chat_service

router = APIRouter(tags=["Chat"])


@router.post("/conversations", response_model=NewConversationResponse)
def new_conversation():
    return {"conversation_id": chat_service.create_conversation()}


@router.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    # chat_service handles its own errors and always returns a result
    # (only an unknown model name is rejected with 400)
    try:
        return chat_service.answer_question(req.question, req.conversation_id, req.model)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/config", response_model=ConfigResponse)
def config():
    """CEC-2: model names and settings from .env (shown in the UI)."""
    return {
        "chat_model": settings.chat_model,
        "baseline_chat_model": settings.baseline_chat_model,
        "embed_model": settings.embed_model,
        "storage_mode": settings.storage_mode.upper(),
        "page_offset": settings.page_offset,
        "top_k": settings.top_k,
    }

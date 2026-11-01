"""Shared LangChain objects: the chat model + the embedding model (both local via Ollama).

CEC-2 Task 3: model names come from .env (CHAT_MODEL = fast model, BASELINE_CHAT_MODEL = old model).
"""
from functools import lru_cache

from langchain_ollama import ChatOllama, OllamaEmbeddings
from app.core.config import settings


@lru_cache(maxsize=8)
def get_chat_model(model_name: str = None, json_mode: bool = False) -> ChatOllama:
    """Return a cached ChatOllama for this model name.
    json_mode=True asks Ollama to output valid JSON only (used for answers, Task 2)."""
    return ChatOllama(
        base_url=settings.ollama_base_url,
        model=model_name or settings.chat_model,
        temperature=settings.llm_temperature,
        num_ctx=settings.num_ctx,
        format="json" if json_mode else "",
    )


def allowed_models() -> list:
    """The only models the API accepts: the fast model and the baseline (both from .env)."""
    return list(dict.fromkeys([settings.chat_model, settings.baseline_chat_model]))


# plain-text model (used for rewriting follow-up questions) -> the fast model
llm = get_chat_model(settings.chat_model)

embeddings = OllamaEmbeddings(
    base_url=settings.ollama_base_url,
    model=settings.embed_model,
)

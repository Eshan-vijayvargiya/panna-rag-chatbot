"""
SEARCH / ASK with conversation continuity (question rewriting).

Flow:
  1. save the user's question
  2. load the previous 1 Q&A pair for this conversation_id
  3. IF there is history -> ask the LLM to REWRITE the follow-up into a
     standalone question (so vague follow-ups like "and carry over?" become
     "What is the carry-over rule for leave?"). No history -> use as-is.
  4. embed the (rewritten) question -> FAISS top-5
  5. fetch raw text + doc_name + page_number of the matches:
        Mode A: from the FAISS doc metadata
        Mode B: from MySQL 'chunks', fetched by chunk_id
  6. CEC-2 Task 2: number the chunks [1]..[k] with their doc_name + page_number,
     LLM must reply ONLY JSON: {"answer": "... [1] ...", "citations": [{id, doc_name, page_number}]}
  7. parse + validate with Pydantic; broken JSON -> retry once -> fallback message
  8. verify citations: only ids that were really retrieved, doc/page taken from OUR data
  9. save the assistant answer (on ANY error, save "answer not generated")
 10. CEC-2 Task 3: time the call, log it to logs/latency.log, return answer + citations + latency
"""
import json
import logging
import os
import re
import time

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import ValidationError

from app.core.config import settings
from app.core.database import get_connection
from app.core.llm import allowed_models, get_chat_model
from app.schemas import Citation, LLMAnswer
from app.services import vector_store

FALLBACK_ANSWER = "Sorry, I couldn't generate a properly formatted answer. Please try asking again."

# ---------------- CEC-2 Task 3: latency log ----------------
os.makedirs("logs", exist_ok=True)
latency_log = logging.getLogger("latency")
if not latency_log.handlers:
    _h = logging.FileHandler("logs/latency.log", encoding="utf-8")
    _h.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
    latency_log.addHandler(_h)
    latency_log.setLevel(logging.INFO)


# prompt that turns a follow-up into a standalone, searchable question
REWRITE_PROMPT = ChatPromptTemplate.from_template("""
Given the previous conversation and a follow-up question, rewrite the
follow-up into a single standalone question that makes sense on its own
(resolve pronouns like "it", "that", "this" using the conversation).
Return ONLY the rewritten question text, nothing else.

Previous conversation:
{history}

Follow-up question: {question}

Standalone question:
""")


# CEC-2 Task 2: the LLM must return ONLY JSON in a fixed schema, citing passage ids inline
RAG_PROMPT = ChatPromptTemplate.from_template("""
You are a helpful assistant answering questions about the user's documents.
Use ONLY the numbered context passages below. Do not invent anything.

Respond with ONLY one valid JSON object (no markdown, no text before or after it) in exactly this format:
{{"answer": "<answer text with a citation tag such as [1] after each fact>", "citations": [{{"id": 1, "doc_name": "<doc_name of passage 1>", "page_number": <page_number of passage 1>}}]}}

Rules:
- Put the passage number in square brackets right after every fact you take from it, e.g. "... was 45% [1]."
- For two passages write [1][2], never [1, 2].
- Use ONLY passage numbers that appear in the context. Never invent document names or page numbers.
- Copy doc_name and page_number exactly from the passage header.
- List every passage number you used in "citations", once each.
- If the context does not contain the answer, return {{"answer": "I could not find this in the documents.", "citations": []}}

Previous conversation (for context):
{history}

Context passages:
{context}

Question: {question}
""")


# ---------------- conversation + message helpers ----------------
def create_conversation() -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("INSERT INTO conversations () VALUES ()")
    conn.commit()
    conv_id = cur.lastrowid
    cur.close()
    conn.close()
    return conv_id


def _save_message(conversation_id: int, role: str, content: str, citation=None) -> None:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
            "INSERT INTO messages (conversation_id, role, content, citation) "
        "VALUES (%s, %s, %s, %s)",
        (conversation_id, role, content, json.dumps(citation) if citation else None),
    )
    conn.commit()
    cur.close()
    conn.close()


def _previous_pair(conversation_id: int):
    """
    Return the previous 1 Q&A pair as (rows_list, history_string).
    rows_list is the raw [(role, content), ...] prior to the just-saved question.
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT role, content FROM messages WHERE conversation_id = %s "
        "ORDER BY message_id DESC LIMIT 3",
        (conversation_id,),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    prev = rows[1:]          # drop the current user question we just inserted
    prev = prev[::-1]        # chronological
    if not prev:
        return [], "(no previous conversation)"
    history = "\n".join(f"{r[0]}: {r[1]}" for r in prev)
    return prev, history


def get_all_messages(conversation_id: int):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT role, content FROM messages WHERE conversation_id = %s ORDER BY message_id",
        (conversation_id,),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return [{"role": r[0], "content": r[1]} for r in rows]


# ---------------- question rewriting (continuity) ----------------
def _rewrite_question(question: str, history: str, model_name: str) -> str:
    """Use history to make a standalone question. Falls back to the original."""
    try:
        chain = REWRITE_PROMPT | get_chat_model(model_name) | StrOutputParser()
        rewritten = chain.invoke({"history": history, "question": question}).strip()
        # safety: if the model returned nothing useful, keep the original
        return rewritten if rewritten else question
    except Exception:
        return question


# ---------------- fetch chunk text + doc/page (A vs B) ----------------
def _retrieve_sources(hits) -> list:
    """Return the retrieved chunks as [{doc_name, page_number, text}, ...] in rank order."""
    mode = settings.storage_mode.upper()
    sources = []

    if mode == "B":
        ids = [h.metadata.get("chunk_id") for h in hits if "chunk_id" in h.metadata]
        if not ids:
            return []
        conn = get_connection()
        cur = conn.cursor()
        marks = ",".join(["%s"] * len(ids))
        cur.execute(
            f"SELECT chunk_id, filename, page_number, chunk_text FROM chunks WHERE chunk_id IN ({marks})", ids
        )
        rows = {r[0]: r for r in cur.fetchall()}
        cur.close()
        conn.close()
        for cid in ids:
            if cid in rows:
                _, fname, page, txt = rows[cid]
                sources.append({"doc_name": fname, "page_number": int(page), "text": txt})
    else:  # mode A — text + metadata already in the FAISS doc
        for h in hits:
            sources.append({
                "doc_name": h.metadata.get("doc_name", "unknown"),
                "page_number": int(h.metadata.get("page_number", 1)),
                "text": h.page_content,
            })
    return sources


def _format_context(sources: list) -> str:
    """Number the chunks: '[1] doc_name: x.pdf | page_number: 4' + text. The numbers are the citation ids."""
    if not sources:
        return "(no relevant context found)"
    return "\n\n".join(
        f"[{i}] doc_name: {s['doc_name']} | page_number: {s['page_number']}\n{s['text']}"
        for i, s in enumerate(sources, start=1)
    )


# ---------------- CEC-2 Task 2: JSON parsing + validation ----------------
def _parse_llm_json(raw: str) -> LLMAnswer:
    """Pull the JSON object out of the reply and validate it with Pydantic. Raises if invalid."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in the reply")
    obj = json.loads(cleaned[start:end + 1])
    # small models sometimes write "citation" or a plain list of ids -> normalise
    cites = obj.get("citations", obj.get("citation", []))
    if not isinstance(cites, list):
        cites = [cites]
    obj["citations"] = [{"id": int(c)} if isinstance(c, (int, str)) and str(c).isdigit() else c
                        for c in cites if isinstance(c, dict) or str(c).isdigit()]
    answer = LLMAnswer.model_validate(obj)
    if not answer.answer.strip():
        raise ValueError("empty answer")
    return answer


def _ask_llm_for_json(model_name: str, inputs: dict):
    """Call the LLM in JSON mode. If the JSON is broken, tell the model and retry.
    Returns (LLMAnswer or None, attempts)."""
    json_llm = get_chat_model(model_name, json_mode=True)
    messages = RAG_PROMPT.format_messages(**inputs)
    for attempt in range(1, settings.max_json_attempts + 1):
        raw = json_llm.invoke(messages).content
        try:
            return _parse_llm_json(raw), attempt
        except (ValueError, json.JSONDecodeError, ValidationError) as err:
            messages = messages + [
                AIMessage(content=raw),
                HumanMessage(content=f"That was not valid JSON for the required format ({err}). "
                                     f"Reply again with ONLY the JSON object."),
            ]
    return None, settings.max_json_attempts


def _verify_citations(llm_answer: LLMAnswer, sources: list):
    """Make every citation point to a chunk that was really retrieved:
       - tags for ids that weren't retrieved are removed (no invented sources)
       - doc_name / page_number come from our DB, not from the LLM
       - tags are renumbered 1, 2, 3... in reading order (same page = same number)"""
    by_id = {i: s for i, s in enumerate(sources, start=1)}
    text = llm_answer.answer

    # "[1, 3]" -> "[1][3]"
    text = re.sub(r"\[(\d+(?:\s*,\s*\d+)+)\]",
                  lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")), text)

    # LLM listed valid citations but forgot the inline tags -> add them at the end
    if not re.search(r"\[\d+\]", text):
        listed = [c.id for c in llm_answer.citations if c.id in by_id]
        if listed:
            text = text.rstrip() + " " + "".join(f"[{i}]" for i in dict.fromkeys(listed))

    new_ids, citations = {}, []

    def renumber(match):
        old = int(match.group(1))
        if old not in by_id:
            return ""                                   # invented -> drop
        key = (by_id[old]["doc_name"], by_id[old]["page_number"])
        if key not in new_ids:
            new_ids[key] = len(new_ids) + 1
            citations.append(Citation(id=new_ids[key], doc_name=key[0], page_number=key[1]))
        return f"[{new_ids[key]}]"

    text = re.sub(r"\[(\d+)\]", renumber, text)
    text = re.sub(r"(\[\d+\])(?:\1)+", r"\1", text)      # "[1][1]" -> "[1]"
    text = re.sub(r"\s+([.,;:])", r"\1", text).strip()   # tidy spaces left by removed tags
    return text, citations


# ---------------- the main ASK flow ----------------
def answer_question(question: str, conversation_id: int, model: str = None) -> dict:
    model_name = model or settings.chat_model
    if model_name not in allowed_models():
        raise ValueError(f"Model '{model_name}' is not allowed. Use one of: {allowed_models()}")

    t_start = time.perf_counter()
    llm_ms, attempts = 0.0, 0

    # 1) save the question
    _save_message(conversation_id, "user", question)

    try:
        # 2) previous 1 Q&A pair
        prev_rows, history = _previous_pair(conversation_id)

        # 3) rewrite the follow-up into a standalone question (only if history exists)
        if prev_rows:
            search_question = _rewrite_question(question, history, model_name)
        else:
            search_question = question

        # 4) embed the (rewritten) question + FAISS top-5
        hits = vector_store.search(search_question, k=settings.top_k)

        # 5) fetch raw text + doc_name + page_number (A/B)
        sources = _retrieve_sources(hits)

        if not sources:
            answer, citations = "I could not find this in the documents.", []
        else:
            # 6-7) JSON answer from the LLM (ORIGINAL question + history), with retry
            t_llm = time.perf_counter()
            llm_answer, attempts = _ask_llm_for_json(model_name, {
                "history": history,
                "context": _format_context(sources),
                "question": question,
            })
            llm_ms = (time.perf_counter() - t_llm) * 1000

            # 8) verify citations against what was retrieved
            if llm_answer is None:
                answer, citations = FALLBACK_ANSWER, []
            else:
                answer, citations = _verify_citations(llm_answer, sources)

        # 9) save assistant answer
        _save_message(conversation_id, "assistant", answer, [c.model_dump() for c in citations])

    except Exception as err:
        print(f"[ask] error: {err}")
        _save_message(conversation_id, "assistant", "answer not generated", None)
        answer, citations = "answer not generated", []

    # 10) latency (Task 3)
    latency_ms = (time.perf_counter() - t_start) * 1000
    latency_log.info(f"model={model_name} | total_ms={latency_ms:.0f} | llm_ms={llm_ms:.0f} | "
                     f"json_attempts={attempts} | citations={len(citations)} | q={question!r}")

    return {
        "answer": answer,
        "citations": citations,
        "conversation_id": conversation_id,
        "model": model_name,
        "latency_ms": round(latency_ms, 1),
        "llm_ms": round(llm_ms, 1),
        "json_attempts": attempts,
    }

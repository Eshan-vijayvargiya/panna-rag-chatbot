"""Panna cloud: the RAG logic without Ollama, FAISS or MySQL, so it runs on free hosting.

Same answer rules as the offline version (app/services/chat_service.py):
  - one chunk per PDF page (long pages split, page number kept)
  - top 5 passages, numbered [1]..[5] with doc name + page
  - the LLM must reply with JSON {"answer", "citations"}; broken JSON -> one retry -> fallback
  - citations are checked: only passages we really retrieved, doc/page taken from OUR data

What changes for the cloud:
  - retrieval: BM25 keyword ranking (numpy) instead of mxbai embeddings + FAISS
  - LLM: a hosted model on Groq (OpenAI-style API) instead of a local Ollama model
  - history: kept in the browser session instead of MySQL
"""
import json
import math
import re
import time
from collections import Counter

import requests

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"
TOP_K = 5
MAX_PAGE_CHARS = 2000
OVERLAP = 200
MAX_JSON_ATTEMPTS = 2
NOT_FOUND = "I could not find this in the documents."
FALLBACK = "Sorry, I couldn't generate a properly formatted answer. Please try asking again."

RAG_PROMPT = """You are a helpful assistant answering questions about the user's documents.
Use ONLY the numbered context passages below. Do not invent anything.

Respond with ONLY one valid JSON object (no markdown, no text before or after it) in exactly this format:
{{"answer": "<answer text with a citation tag such as [1] after each fact>", "citations": [{{"id": 1, "doc_name": "<doc_name of passage 1>", "page_number": <page_number of passage 1>}}]}}

Rules:
- Put the passage number in square brackets right after every fact you take from it, e.g. "... was 45% [1]."
- For two passages write [1][2], never [1, 2].
- Use ONLY passage numbers that appear in the context. Never invent document names or page numbers.
- List every passage number you used in "citations", once each.
- If the context does not contain the answer, return {{"answer": "{not_found}", "citations": []}}

Previous conversation (for context):
{history}

Context passages:
{context}

Question: {question}
"""

REWRITE_PROMPT = """Given the previous conversation and a follow-up question, rewrite the follow-up
into a single standalone question that makes sense on its own (resolve words like "it", "that", "this").
Return ONLY the rewritten question text, nothing else.

Previous conversation:
{history}

Follow-up question: {question}

Standalone question:"""


# ---------------- 1. PDF -> page chunks ----------------
def pdf_to_chunks(file_obj, doc_name: str) -> list:
    """Read a PDF and return [{doc_name, page_number, text}], one per page (long pages split)."""
    from pypdf import PdfReader

    chunks = []
    for i, page in enumerate(PdfReader(file_obj).pages):
        text = re.sub(r"[ \t]+", " ", page.extract_text() or "").strip()
        if not text:
            continue  # scanned page with no text layer
        start = 0
        while start < len(text):
            piece = text[start:start + MAX_PAGE_CHARS]
            chunks.append({"doc_name": doc_name, "page_number": i + 1, "text": piece})
            if start + MAX_PAGE_CHARS >= len(text):
                break
            start += MAX_PAGE_CHARS - OVERLAP
    return chunks


# ---------------- 2. BM25 retrieval ----------------
STOP = set("a an the of to in on for and or is are was were be by with at as it this that what which who how "
           "do does did can i we you my our your from about any there their".split())


def tokenize(text: str) -> list:
    return [w for w in re.findall(r"[a-z0-9₹%]+", text.lower()) if w not in STOP]


class BM25:
    """Okapi BM25: scores passages by matching words, rewarding rare words and penalising long passages."""

    def __init__(self, chunks: list, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.docs = [Counter(tokenize(c["text"])) for c in chunks]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 0
        n = len(self.docs)
        df = Counter(w for d in self.docs for w in d)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b = k1, b

    def search(self, query: str, k: int = TOP_K) -> list:
        q = tokenize(query)
        scores = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for w in q:
                if w in d:
                    tf = d[w]
                    s += self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
            scores.append(s)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self.chunks[i] for i in order[:k] if scores[i] > 0]


# ---------------- 3. LLM call (Groq, OpenAI-style) ----------------
def groq_chat(prompt: str, api_key: str, model: str = DEFAULT_MODEL, json_mode: bool = False) -> str:
    body = {"model": model, "temperature": 0, "messages": [{"role": "user", "content": prompt}]}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if model.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = "low"  # quick answers; these models think before replying
    r = requests.post(GROQ_URL, headers={"Authorization": f"Bearer {api_key}"}, json=body, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"Groq error {r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"]["content"] or ""


# ---------------- 4. answer with verified citations ----------------
def format_context(sources: list) -> str:
    return "\n\n".join(
        f"[{i}] doc_name: {s['doc_name']} | page_number: {s['page_number']}\n{s['text']}"
        for i, s in enumerate(sources, 1)
    )


def parse_json(raw: str):
    """Pull the first {...} block out of the reply and load it; None if it is not usable."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
        return None
    if not isinstance(data.get("citations", []), list):
        return None
    return data


def verify_citations(data: dict, sources: list) -> tuple:
    """Keep only citations to passages we really retrieved; take doc/page from our data, not the LLM's."""
    ids_in_text = [int(x) for x in re.findall(r"\[(\d+)\]", data["answer"])]
    ids_listed = []
    for c in data.get("citations", []):
        try:
            ids_listed.append(int(c.get("id") if isinstance(c, dict) else c))
        except (TypeError, ValueError):
            pass
    valid = [i for i in dict.fromkeys(ids_in_text + ids_listed) if 1 <= i <= len(sources)]
    answer = re.sub(r"\[(\d+)\]", lambda m: m.group(0) if 1 <= int(m.group(1)) <= len(sources) else "",
                    data["answer"]).strip()
    citations = [{"id": i, "doc_name": sources[i - 1]["doc_name"], "page_number": sources[i - 1]["page_number"],
                  "text": sources[i - 1]["text"]} for i in valid]
    return answer, citations


def answer_question(question: str, index: BM25, history: list, llm) -> dict:
    """history = [(role, text), ...]; llm(prompt, json_mode) -> str. Returns answer, citations, timings."""
    t0 = time.time()
    hist_text = "\n".join(f"{r}: {t}" for r, t in history[-2:]) or "(no previous conversation)"
    search_q = question
    if history:
        try:
            search_q = llm(REWRITE_PROMPT.format(history=hist_text, question=question), False).strip() or question
        except Exception:
            search_q = question
    sources = index.search(search_q)
    if not sources:
        return {"answer": NOT_FOUND, "citations": [], "search_question": search_q, "seconds": round(time.time() - t0, 2)}
    prompt = RAG_PROMPT.format(history=hist_text, context=format_context(sources), question=search_q,
                               not_found=NOT_FOUND)
    data = None
    for _ in range(MAX_JSON_ATTEMPTS):
        data = parse_json(llm(prompt, True))
        if data:
            break
    if not data:
        return {"answer": FALLBACK, "citations": [], "search_question": search_q, "seconds": round(time.time() - t0, 2)}
    answer, citations = verify_citations(data, sources)
    return {"answer": answer, "citations": citations, "search_question": search_q,
            "seconds": round(time.time() - t0, 2)}

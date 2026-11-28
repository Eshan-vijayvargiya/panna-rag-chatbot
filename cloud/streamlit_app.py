"""Panna (cloud demo): chat with PDFs, every answer cites the page it came from.

Run locally:  streamlit run cloud/streamlit_app.py   (needs GROQ_API_KEY in .streamlit/secrets.toml or env)
"""
import io
import os
from pathlib import Path

import streamlit as st

import panna_core as core

HERE = Path(__file__).parent
SAMPLE = HERE / "sample_docs" / "NovaTech_HR_Policy.pdf"
MAX_FILES, MAX_MB = 5, 10

st.set_page_config(page_title="Panna · chat with your PDFs", page_icon="📄", layout="wide")


def secret(name, default=None):
    try:
        return st.secrets.get(name, os.environ.get(name, default))
    except Exception:  # no secrets file at all
        return os.environ.get(name, default)


API_KEY = secret("GROQ_API_KEY")
MODEL = secret("GROQ_MODEL", core.DEFAULT_MODEL)


def llm(prompt, json_mode):
    return core.groq_chat(prompt, API_KEY, MODEL, json_mode)


@st.cache_resource(show_spinner=False)
def build_index(files: tuple):
    """files = ((name, bytes), ...). Cached so the same PDFs are not re-read on every question."""
    chunks = []
    for name, data in files:
        chunks += core.pdf_to_chunks(io.BytesIO(data), name)
    return core.BM25(chunks), chunks


# ---------------- sidebar: documents ----------------
with st.sidebar:
    st.title("📄 Panna")
    st.caption("Ask questions about PDFs. Every answer shows the page it came from.")
    uploads = st.file_uploader(f"Upload PDFs (up to {MAX_FILES}, {MAX_MB} MB each)", type="pdf",
                               accept_multiple_files=True)
    use_sample = st.toggle("Include the sample HR handbook", value=not uploads)
    files = []
    for f in (uploads or [])[:MAX_FILES]:
        if f.size > MAX_MB * 1024 * 1024:
            st.warning(f"{f.name} is over {MAX_MB} MB and was skipped.")
            continue
        files.append((f.name, f.getvalue()))
    if use_sample and SAMPLE.exists():
        files.append((SAMPLE.name, SAMPLE.read_bytes()))

    if files:
        index, chunks = build_index(tuple(files))
        pages = len({(c["doc_name"], c["page_number"]) for c in chunks})
        st.success(f"{len(files)} document(s), {pages} pages with text ready.")
        if not chunks:
            st.error("No text found. Scanned PDFs (pictures of pages) need OCR first.")
    else:
        index, chunks = None, []
        st.info("Upload a PDF or switch on the sample handbook.")

    if st.button("New conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    with st.expander("How it works"):
        st.markdown(
            "1. Each PDF page becomes one searchable passage.\n"
            "2. Your question is matched to the 5 best pages (BM25 keyword ranking).\n"
            "3. A Llama-family model on Groq answers **only** from those pages, as JSON.\n"
            "4. Every citation is checked: Panna keeps only pages it really found, so it can't invent a page.\n\n"
            "The full offline version runs on a laptop with Ollama, FAISS and MySQL "
            "(see the project README)."
        )
    st.caption(f"Model: `{MODEL}`")

# ---------------- main: chat ----------------
st.header("Chat with your documents")
if not API_KEY:
    st.error("The app owner hasn't added a GROQ_API_KEY secret yet, so answers are switched off.")
    st.stop()

st.session_state.setdefault("messages", [])
if not st.session_state.messages and use_sample and not uploads:
    st.caption("Try: *How many days of earned leave do employees get?* · "
               "*What is the hotel limit when travelling?* · *And how soon must I claim it?*")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        for c in m.get("citations", []):
            with st.expander(f"[{c['id']}] {c['doc_name']}, page {c['page_number']}"):
                st.write(c["text"])

question = st.chat_input("Ask about your documents", disabled=index is None or not chunks)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Reading the pages..."):
            history = [(m["role"], m["content"]) for m in st.session_state.messages[:-1]]
            try:
                out = core.answer_question(question, index, history, llm)
            except Exception as e:
                out = {"answer": f"Something went wrong talking to the model: {e}", "citations": [], "seconds": 0}
        st.markdown(out["answer"])
        for c in out["citations"]:
            with st.expander(f"[{c['id']}] {c['doc_name']}, page {c['page_number']}"):
                st.write(c["text"])
        if out.get("search_question") and out["search_question"] != question:
            st.caption(f"Searched for: *{out['search_question']}*")
        st.caption(f"{out['seconds']} s")
    st.session_state.messages.append({"role": "assistant", "content": out["answer"],
                                      "citations": out["citations"]})

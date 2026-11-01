"""
Streamlit chatbot UI (frontend).

Start with run_ui.py (press Run), or:  streamlit run frontend/app.py
The backend (run_api.py) must be running too.

- auto-creates one conversation_id per browser session
- sidebar: upload a PDF (+ optional page offset) -> ingest, re-index all, DB check, model choice
- main: chat; each answer shows clickable [1] [2] citation markers and a Sources list
  (CEC-2 Task 2: hover a marker -> "doc — Page N" + matching source highlighted; click -> jumps to it)
- renders the chat box + uploader even if the backend is momentarily down
"""
import html
import json
import re

import requests
import streamlit as st

API = "http://localhost:8001"

st.set_page_config(
    page_title="PDF Chatbot", page_icon="📄",
    layout="centered", initial_sidebar_state="expanded",
)
st.title("📄 PDF Chatbot")
st.caption("Ask questions about your ingested documents — answers come from the PDFs, with page citations.")

# ---- CEC-2: styles for citation markers + sources ----
st.markdown("""
<style>
.answer-box { font-size: 1rem; line-height: 1.7; }
a.cite { position: relative; display: inline-block; min-width: 1.35em; padding: 0 .3em; margin: 0 .1em;
         border: 1px solid #1f5fbf; border-radius: 5px; background: #e6eefb; color: #1f5fbf !important;
         font-size: .75em; font-weight: 700; line-height: 1.5; text-align: center; text-decoration: none !important;
         vertical-align: .15em; cursor: pointer; }
a.cite:hover { background: #1f5fbf; color: #fff !important; }
a.cite .tip { visibility: hidden; opacity: 0; position: absolute; bottom: 135%; left: 50%; transform: translateX(-50%);
              white-space: nowrap; background: #1d1f24; color: #fff; font-weight: 500; font-size: .95em;
              padding: 4px 8px; border-radius: 6px; z-index: 10; transition: opacity .12s; pointer-events: none; }
a.cite:hover .tip { visibility: visible; opacity: 1; }
.sources-title { margin: .9rem 0 .3rem; font-size: .8rem; font-weight: 700; letter-spacing: .06em;
                 text-transform: uppercase; color: #6b6f78; }
ul.sources { list-style: none; padding: 0; margin: 0; }
ul.sources li { padding: .35rem .6rem; border-radius: 6px; margin: 0 0 .15rem; transition: background .15s; }
ul.sources li b { color: #1f5fbf; margin-right: .4rem; }
ul.sources li:target { background: #fff3c4; }
</style>
""", unsafe_allow_html=True)


def backend_up() -> bool:
    try:
        requests.get(f"{API}/", timeout=3)
        return True
    except Exception:
        return False


@st.cache_data(ttl=30)
def get_config() -> dict:
    try:
        return requests.get(f"{API}/config", timeout=5).json()
    except Exception:
        return {}


def render_answer(answer: str, citations: list, key: str) -> str:
    """CEC-2 Task 2: turn every [n] into a marker (hover = doc + page) and list the sources below."""
    by_id = {str(c["id"]): c for c in citations}

    def marker(m):
        c = by_id.get(m.group(1))
        if not c:
            return ""
        label = html.escape(f"{c['doc_name']} — Page {c['page_number']}")
        return (f'<a class="cite c{c["id"]}" href="#{key}-src-{c["id"]}" title="{label}">'
                f'{c["id"]}<span class="tip">{label}</span></a>')

    body = html.escape(answer).replace("$", "&#36;").replace("\n", "<br>")
    body = re.sub(r"\[(\d+)\]", marker, body)

    parts = [f'<div class="answer-box" id="{key}">{body}']
    if citations:
        # hovering marker n highlights source n (CSS :has), clicking jumps to it (:target)
        hover_css = "".join(
            f"#{key}:has(a.c{c['id']}:hover) #{key}-src-{c['id']}{{background:#fff3c4;}}" for c in citations)
        items = "".join(
            f'<li id="{key}-src-{c["id"]}"><b>[{c["id"]}]</b>{html.escape(c["doc_name"])} — Page {c["page_number"]}</li>'
            for c in citations)
        parts.append(f'<style>{hover_css}</style><div class="sources-title">Sources</div><ul class="sources">{items}</ul>')
    parts.append("</div>")
    return "".join(parts)


def show_assistant(m: dict, idx: int) -> None:
    """Draw one assistant answer: text with markers, Sources list, latency line, raw JSON."""
    st.markdown(render_answer(m["content"], m.get("citations", []), f"msg{idx}"), unsafe_allow_html=True)
    if m.get("model"):
        st.caption(f"🤖 {m['model']} · ⏱️ {m.get('latency_ms', 0):,.0f} ms "
                   f"(LLM {m.get('llm_ms', 0):,.0f} ms) · JSON attempts: {m.get('json_attempts', 0)}")
    with st.expander("🧾 Raw JSON response"):
        st.code(json.dumps({"answer": m["content"], "citations": m.get("citations", [])},
                           indent=2, ensure_ascii=False), language="json")


# ---- session state ----
if "messages" not in st.session_state:
    st.session_state.messages = []

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None
    try:
        r = requests.post(f"{API}/conversations", timeout=5)
        if r.status_code == 200:
            st.session_state.conversation_id = r.json()["conversation_id"]
    except Exception:
        st.session_state.conversation_id = None

if not backend_up():
    st.error(
        f"⚠️ Cannot reach the backend at {API}.  "
        "Start **run_api.py** first, then refresh this page."
    )

cfg = get_config()

# ---- sidebar: upload / ingest ----
with st.sidebar:
    st.header("📁 Documents")
    st.write("Upload a PDF to add it to the knowledge base.")
    pdf = st.file_uploader("Choose a PDF", type="pdf")
    offset = st.number_input(
        "Page offset", value=int(cfg.get("page_offset", 0)), step=1,
        help="0 = first PDF page is page 1. Use -2 if the PDF has 2 cover pages before printed page 1.",
    )
    if pdf is not None and st.button("Ingest document", use_container_width=True):
        with st.spinner("Ingesting… (one chunk per page → embed → store)"):
            try:
                files = {"file": (pdf.name, pdf.getvalue(), "application/pdf")}
                r = requests.post(f"{API}/documents/upload", files=files,
                                  data={"page_offset": int(offset)}, timeout=600)
                if r.status_code == 200:
                    d = r.json()
                    skipped = f", skipped empty pages {d['empty_pages_skipped']}" if d["empty_pages_skipped"] else ""
                    st.success(f"✅ Ingested '{d['filename']}' — {d['chunks']} chunks = {d['non_empty_pages']} "
                               f"non-empty pages (pages {d['first_page_number']}–{d['last_page_number']}{skipped}, "
                               f"mode {d['storage_mode']}).")
                else:
                    st.error(f"Upload failed: {r.json().get('detail', r.text)}")
            except Exception as e:
                st.error(f"Could not reach backend: {e}")

    if st.button("🔄 Re-index all documents", use_container_width=True,
                 help="Deletes old chunks (0-based pages) and re-ingests every PDF page by page."):
        with st.spinner("Re-indexing every PDF…"):
            try:
                r = requests.post(f"{API}/documents/reindex", timeout=1800)
                if r.status_code == 200:
                    st.success(f"✅ Re-indexed {len(r.json())} document(s).")
                    st.dataframe([{"document": d["filename"], "pages": d["total_pages"], "chunks": d["chunks"],
                                   "page numbers": f"{d['first_page_number']}–{d['last_page_number']}"}
                                  for d in r.json()], hide_index=True)
                else:
                    st.error(r.json().get("detail", r.text))
            except Exception as e:
                st.error(f"Could not reach backend: {e}")

    if st.button("🔍 Check page numbers in DB", use_container_width=True):
        try:
            c = requests.get(f"{API}/documents/db-check", timeout=60).json()
            st.write(f"**Smallest page number:** FAISS {c['faiss_min_page_number']} · MySQL {c['mysql_min_page_number']}")
            st.write(f"**Rows with page 0:** FAISS {c['faiss_page_zero_count']} · MySQL {c['mysql_page_zero_count']}")
            st.dataframe([{"document": d["doc_name"], "non-empty pages": d["non_empty_pages"],
                           "chunks": d["chunks_in_faiss"]} for d in c["documents"]], hide_index=True)
        except Exception as e:
            st.error(f"Could not reach backend: {e}")

    st.divider()
    st.header("🤖 Model")
    model_options = [m for m in [cfg.get("chat_model"), cfg.get("baseline_chat_model")] if m]
    model_options = list(dict.fromkeys(model_options))
    model = st.selectbox(
        "Answer with", model_options or ["(backend offline)"],
        format_func=lambda m: f"{m} (fast, default)" if m == cfg.get("chat_model") else f"{m} (baseline)",
    )

    st.divider()
    st.caption(f"Conversation ID: {st.session_state.conversation_id}")
    if st.button("🗑️ New conversation", use_container_width=True):
        st.session_state.messages = []
        try:
            r = requests.post(f"{API}/conversations", timeout=5)
            st.session_state.conversation_id = r.json()["conversation_id"]
        except Exception:
            st.session_state.conversation_id = None
        st.rerun()

# ---- show history ----
for i, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        if m["role"] == "assistant":
            show_assistant(m, i)
        else:
            st.write(m["content"])

# ---- chat input (always rendered) ----
if prompt := st.chat_input("Ask about the documents…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            reply = {"role": "assistant", "content": "answer not generated", "citations": []}
            try:
                if st.session_state.conversation_id is None:
                    r0 = requests.post(f"{API}/conversations", timeout=5)
                    st.session_state.conversation_id = r0.json()["conversation_id"]
                r = requests.post(f"{API}/ask", json={
                    "question": prompt,
                    "conversation_id": st.session_state.conversation_id,
                    "model": model if model_options else None,
                }, timeout=600)
                if r.status_code == 200:
                    data = r.json()
                    reply.update(content=data.get("answer", "answer not generated"),
                                 citations=data.get("citations", []), model=data.get("model"),
                                 latency_ms=data.get("latency_ms"), llm_ms=data.get("llm_ms"),
                                 json_attempts=data.get("json_attempts"))
                else:
                    reply["content"] = f"Backend error: {r.json().get('detail', r.text)}"
            except Exception as e:
                reply["content"] = f"Could not reach backend: {e}"
        show_assistant(reply, len(st.session_state.messages))

    st.session_state.messages.append(reply)

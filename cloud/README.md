# Panna: cloud demo

A light version of Panna that runs on Streamlit Community Cloud, so anyone can try it from a link.
The full offline version (Ollama + FAISS + MySQL + FastAPI) is in the folders above and runs on a laptop.

| | Offline version (laptop) | Cloud demo (this folder) |
|---|---|---|
| Finding pages | `mxbai-embed-large` embeddings + FAISS | BM25 keyword ranking |
| Answering | `llama3.2:1b` on Ollama | `openai/gpt-oss-20b` on Groq (free API key) |
| Chat history | MySQL | Browser session |
| Same rules | one chunk per page, top 5 pages, JSON answers, 1 retry, citations checked against what was really retrieved | same |

Free hosts can't run Ollama or MySQL, so the cloud demo swaps those two parts and keeps the answer rules.

## Run it locally
```bash
pip install -r cloud/requirements.txt
# put GROQ_API_KEY = "your-key" in .streamlit/secrets.toml
streamlit run cloud/streamlit_app.py
```

## Tests (no API key needed)
```bash
cd cloud && python test_core.py
```
Checks that the right page is found, that an invented passage number is dropped, that broken JSON is retried once
and then falls back, and that follow-up questions are rewritten before searching.

The sample handbook (`sample_docs/NovaTech_HR_Policy.pdf`) is a fictional company policy used for testing.

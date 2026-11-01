"""CEC-2 Task 3: LATENCY COMPARISON — old model vs new faster model. Press ▶ Run on this file.

run_api.py (and Ollama + MySQL) must be running, and your PDFs must be ingested.
For each model in .env (BASELINE_CHAT_MODEL = old, CHAT_MODEL = new) it:
  1. sends one warm-up question (not counted — Ollama loads the model into memory)
  2. asks the same questions, each in a fresh conversation, and times them
  3. checks every answer is valid JSON with correct citations (page >= 1)

Results are written to results/:
  latency_comparison.md   -> table to paste into the submission
  latency_raw.csv         -> every single measurement
  sample_responses.json   -> full JSON answers for 3 questions (deliverable)

Change QUESTIONS below if you ingest different PDFs (keep at least 5).
"""
import csv
import json
import os
import statistics
import time

import requests

API = "http://127.0.0.1:8001"
RUNS_PER_QUESTION = 1            # set to 3 for a more stable average
RESULTS_DIR = "results"

# Questions about the two PDFs in data/uploads
QUESTIONS = [
    "What percentage of Swiss fitness center users consumed at least one supplement per week?",
    "Which supplements were the most prevalent among the Swiss fitness center users?",
    "What were the most frequently used information sources about supplements?",
    "Which theories or frameworks were used to study actual fitness supplement consumption?",
    "How big is the sports supplement market and what is it projected to be worth by 2025?",
]

FALLBACKS = {"answer not generated",
             "Sorry, I couldn't generate a properly formatted answer. Please try asking again."}


def ask(question: str, model: str) -> dict:
    """Ask one question in a NEW conversation (so no history/rewrite affects the timing)."""
    conv = requests.post(f"{API}/conversations", timeout=30).json()["conversation_id"]
    t0 = time.perf_counter()
    r = requests.post(f"{API}/ask", json={"question": question, "conversation_id": conv, "model": model},
                      timeout=900)
    wall_ms = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    data = r.json()
    cites = data.get("citations", [])
    return {
        "model": model,
        "question": question,
        "wall_ms": round(wall_ms, 1),                     # what the user waits (client side)
        "server_ms": data.get("latency_ms"),              # measured inside the API
        "llm_ms": data.get("llm_ms"),                     # LLM generation only
        "valid_json": data.get("json_attempts", 0) > 0 and data["answer"] not in FALLBACKS,
        "json_attempts": data.get("json_attempts", 0),
        "citations": len(cites),
        "citations_ok": len(cites) > 0 and all(c["page_number"] >= 1 and c["doc_name"] for c in cites),
        "response": {"answer": data["answer"], "citations": cites},
    }


def run() -> list:
    cfg = requests.get(f"{API}/config", timeout=30).json()
    models = [cfg["baseline_chat_model"], cfg["chat_model"]]
    rows = []
    for model in models:
        print(f"\n=== {model} ===  (warm-up…)")
        ask(QUESTIONS[0], model)                          # warm-up, not counted
        for q in QUESTIONS:
            for _ in range(RUNS_PER_QUESTION):
                row = ask(q, model)
                rows.append(row)
                print(f"  {row['wall_ms']:>9,.0f} ms | json ok={row['valid_json']} | "
                      f"citations={row['citations']} | {q[:60]}")
    return rows, models


def markdown(rows: list, models: list) -> str:
    old, new = models
    mean = lambda m, key, q=None: statistics.mean(
        r[key] for r in rows if r["model"] == m and (q is None or r["question"] == q))
    lines = [f"# Latency comparison — `{old}` (old) vs `{new}` (new)", "",
             f"| # | Question | {old} (ms) | {new} (ms) | Speed-up |", "|---|---|---|---|---|"]
    for i, q in enumerate(QUESTIONS, 1):
        o, n = mean(old, "wall_ms", q), mean(new, "wall_ms", q)
        lines.append(f"| {i} | {q} | {o:,.0f} | {n:,.0f} | {o / n:.2f}× |")
    o, n = mean(old, "wall_ms"), mean(new, "wall_ms")
    lines.append(f"| | **Average** | **{o:,.0f}** | **{n:,.0f}** | **{o / n:.2f}×** |")

    def count(m, key):
        mine = [r for r in rows if r["model"] == m]
        return f"{sum(r[key] for r in mine)}/{len(mine)}"

    lines += ["", f"| Check | {old} | {new} |", "|---|---|---|",
              f"| Valid JSON | {count(old, 'valid_json')} | {count(new, 'valid_json')} |",
              f"| Answers with correct citations (doc + page ≥ 1) | {count(old, 'citations_ok')} | {count(new, 'citations_ok')} |",
              f"| Average LLM time only (ms) | {mean(old, 'llm_ms'):,.0f} | {mean(new, 'llm_ms'):,.0f} |",
              "", f"Average response time reduced by **{(1 - n / o) * 100:.0f}%**."]
    return "\n".join(lines)


def save(rows: list, models: list) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    table = markdown(rows, models)
    with open(f"{RESULTS_DIR}/latency_comparison.md", "w", encoding="utf-8") as f:
        f.write(table)
    fields = ["model", "question", "wall_ms", "server_ms", "llm_ms", "valid_json", "json_attempts", "citations"]
    with open(f"{RESULTS_DIR}/latency_raw.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: r[k] for k in fields} for r in rows)
    samples = [{"question": r["question"], "model": r["model"], "response": r["response"]}
               for r in rows if r["model"] == models[1]][:3]
    with open(f"{RESULTS_DIR}/sample_responses.json", "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)
    print("\n" + table + f"\n\nSaved to {RESULTS_DIR}/")


if __name__ == "__main__":
    rows, models = run()
    save(rows, models)

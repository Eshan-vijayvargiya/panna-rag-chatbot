"""Offline tests for panna_core (no API key needed): python test_core.py"""
import json
from pathlib import Path
import panna_core as core

chunks = core.pdf_to_chunks(open(Path(__file__).parent / "sample_docs/NovaTech_HR_Policy.pdf", "rb"), "NovaTech_HR_Policy.pdf")
index = core.BM25(chunks)
assert len(chunks) == 3, len(chunks)

# retrieval finds the right page
assert index.search("hotel stay limit per night")[0]["page_number"] == 2
assert index.search("core working hours")[0]["page_number"] == 1
assert index.search("zzzz qqqq") == []

def fake(reply):
    calls = []
    def llm(prompt, json_mode):
        calls.append(json_mode)
        return reply(prompt, len(calls)) if callable(reply) else reply
    return llm, calls

# 1. good answer, plus an invented passage [9] that must be dropped
good = json.dumps({"answer": "The hotel limit is ₹4,000 per night [1] and claims are due in 15 days [9].",
                   "citations": [{"id": 1, "doc_name": "made-up.pdf", "page_number": 99}, {"id": 9}]})
llm, calls = fake(good)
out = core.answer_question("What is the hotel limit?", index, [], llm)
assert [c["id"] for c in out["citations"]] == [1], out["citations"]
assert out["citations"][0]["doc_name"] == "NovaTech_HR_Policy.pdf" and out["citations"][0]["page_number"] == 2
assert "[9]" not in out["answer"] and calls == [True]

# 2. broken JSON twice -> fallback, exactly 2 tries
llm, calls = fake("Sure! The answer is ...")
out = core.answer_question("What is the hotel limit?", index, [], llm)
assert out["answer"] == core.FALLBACK and len(calls) == 2

# 3. JSON wrapped in markdown fences still parses
llm, _ = fake("```json\n" + good + "\n```")
assert core.answer_question("hotel limit?", index, [], llm)["citations"]

# 4. follow-up gets rewritten before search (one plain call, then one JSON call)
def reply(prompt, n):
    return "How soon must travel reimbursement claims be submitted?" if n == 1 else good
llm, calls = fake(reply)
out = core.answer_question("and how soon must I claim it?", index, [("user", "hotel limit?"), ("assistant", "₹4,000 [1]")], llm)
assert calls == [False, True] and out["search_question"].startswith("How soon")

# 5. nothing retrieved -> not-found answer, no LLM call
llm, calls = fake(good)
assert core.answer_question("zzzz qqqq", index, [], llm)["answer"] == core.NOT_FOUND and calls == []
print("all panna_core tests passed")

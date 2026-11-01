"""CEC-2 Task 1 + 4: RE-INGEST every PDF in data/uploads from scratch. Press ▶ Run on this file.

- deletes the old FAISS index and the old MySQL chunk/document rows (0-based pages, fixed-size chunks)
- re-ingests each PDF page by page with real 1-based page numbers
- prints the acceptance check (no page 0, chunks == non-empty pages)

Ollama and MySQL must be running. Stop run_api.py first, then start it again afterwards
so it loads the new index.
"""
from app.core.database import init_db
from app.services import ingest_service, vector_store

if __name__ == "__main__":
    init_db()
    vector_store.load_index()

    for r in ingest_service.reindex_all():
        print(f"{r['filename']}: {r['total_pages']} pages -> {r['chunks']} chunks | "
              f"non-empty pages = {r['non_empty_pages']} | empty skipped = {r['empty_pages_skipped']} | "
              f"page numbers {r['first_page_number']}-{r['last_page_number']} (offset {r['page_offset']})")

    check = ingest_service.db_check()
    print()
    print(f"FAISS chunks          : {check['faiss_chunks']}")
    print(f"Smallest page_number  : FAISS {check['faiss_min_page_number']} | MySQL {check['mysql_min_page_number']}")
    print(f"Rows with page 0      : FAISS {check['faiss_page_zero_count']} | MySQL {check['mysql_page_zero_count']}")
    for d in check["documents"]:
        ok = "OK" if d["chunks_in_faiss"] == d["non_empty_pages"] else "different (MAX_PAGE_CHARS split long pages)"
        print(f"  {d['doc_name']}: chunks {d['chunks_in_faiss']} vs non-empty pages {d['non_empty_pages']} -> {ok}")

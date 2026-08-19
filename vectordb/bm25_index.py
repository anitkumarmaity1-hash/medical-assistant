# vectordb/bm25_index.py
# A real, corpus-wide BM25 index — audit item 11.
#
# The old design ran BM25 only over the handful of chunks Pinecone had
# already returned for a query, which means BM25 could never surface a
# keyword-heavy match (a drug name, an exact dosage, an ICD code) that
# the dense embedding didn't already rank in Pinecone's top-k. That's
# not really "hybrid retrieval" — it's dense retrieval with a rerank
# step bolted on.
#
# This module builds a real BM25Okapi index over every chunk in the
# corpus, persists it to disk as JSON at ingestion time (built_bm25_corpus,
# called from the ingestion notebook right after chunking), and loads +
# caches it once per process at query time (load_bm25_index). With
# ~9 PDFs / a few thousand chunks, an in-memory BM25Okapi is cheap —
# there's no need for a separate search server.

import os
import json
import re
from rank_bm25 import BM25Okapi

BM25_CORPUS_PATH = os.getenv("BM25_CORPUS_PATH", "vectordb/bm25_corpus.json")

_bm25_index = None       # cached BM25Okapi instance
# cached list of {"chunk_id", "source", "text"} aligned with the index
_bm25_entries = None


def _tokenize(text: str) -> list:
    """Simple whitespace/word tokenizer, shared by build and query time
    so tokenization is identical on both sides."""
    return re.findall(r"\w+", text.lower())


def build_bm25_corpus(chunks: list) -> None:
    """
    Persists the full corpus (one entry per chunk: id, source, text) to
    disk as JSON, tokenized ahead of time. Call this once, right after
    chunk_documents(), from the ingestion notebook — it's the
    authoritative build step for the BM25 side of hybrid retrieval.

    Re-running ingestion overwrites the file wholesale (matches the
    "re-ingest = replace" semantics of the Pinecone upsert path).
    """
    entries = []
    for chunk in chunks:
        meta = chunk.metadata
        role = meta.get("role", [])
        if isinstance(role, str):
            role = [role]
        entries.append({
            "chunk_id": meta.get("chunk_id"),
            "source": meta.get("source", "unknown"),
            "role": role,           # RBAC tag, so BM25-only hits can still be filtered
            "specialty": meta.get("specialty", ""),
            "text": chunk.page_content,
        })

    os.makedirs(os.path.dirname(BM25_CORPUS_PATH) or ".", exist_ok=True)
    with open(BM25_CORPUS_PATH, "w") as f:
        json.dump(entries, f)

    print(
        f"✅ BM25 corpus persisted: {len(entries)} chunks → {BM25_CORPUS_PATH}")


def load_bm25_index():
    """
    Loads and builds the BM25Okapi index once per process, caching it
    at module level (rebuilding it per-request would be wasteful — it's
    O(corpus size), not O(query)).

    Returns (bm25_index, entries) or (None, None) if no corpus file has
    been built yet, so callers can degrade gracefully to dense-only
    retrieval instead of crashing.
    """
    global _bm25_index, _bm25_entries

    if _bm25_index is not None:
        return _bm25_index, _bm25_entries

    if not os.path.exists(BM25_CORPUS_PATH):
        print(f"   ⚠️  No BM25 corpus found at {BM25_CORPUS_PATH} — "
              f"run ingestion's build_bm25_corpus() first. Hybrid search "
              f"will fall back to dense-only until then.")
        return None, None

    with open(BM25_CORPUS_PATH, "r") as f:
        entries = json.load(f)

    tokenized_corpus = [_tokenize(e["text"]) for e in entries]
    _bm25_index = BM25Okapi(tokenized_corpus)
    _bm25_entries = entries
    print(f"✅ BM25 index loaded: {len(entries)} chunks")
    return _bm25_index, _bm25_entries


def bm25_search(query: str, accessible_roles: list, top_k: int = 20) -> list:
    """
    Searches the FULL corpus (not just a Pinecone candidate pool) and
    returns the top_k chunks ranked by BM25 score, as
    {"source", "chunk_id", "text", "bm25_score"} dicts.

    `accessible_roles` enforces RBAC on the BM25 side too — the BM25
    corpus is built independently of Pinecone, so without this filter a
    keyword-only match against restricted content could leak to a role
    that isn't supposed to see it, even though the dense/Pinecone path
    is correctly filtered. A chunk is kept if ANY of its tagged roles
    intersects `accessible_roles`.

    Returns [] if no corpus has been built yet.
    """
    bm25, entries = load_bm25_index()
    # load_bm25_index() always returns (None, None) together (see its
    # docstring) — checking both here, not just bm25, lets the type
    # checker narrow `entries` from Optional[list] to list for the rest
    # of this function, matching what's actually guaranteed at runtime.
    if bm25 is None or entries is None:
        return []

    accessible_set = set(accessible_roles)
    scores = bm25.get_scores(_tokenize(query))

    # Rank ALL entries first, then filter — filtering before ranking
    # would change relative BM25 statistics (IDF is corpus-wide by
    # design), so we rank over the whole corpus and only drop
    # inaccessible chunks from the final candidate list.
    ranked = sorted(range(len(entries)), key=lambda i: scores[i], reverse=True)

    results = []
    for i in ranked:
        entry_roles = set(entries[i].get("role", []))
        if entry_roles and not (entry_roles & accessible_set):
            continue
        results.append({
            "source": entries[i]["source"],
            "chunk_id": entries[i]["chunk_id"],
            "specialty": entries[i].get("specialty", ""),
            "text": entries[i]["text"],
            "bm25_score": float(scores[i]),
        })
        if len(results) >= top_k:
            break

    return results

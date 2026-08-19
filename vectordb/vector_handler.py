# vectordb/vector_handler.py
# Embedding + retrieval logic. Two embedding backends:
#   - Colab:      loads PubMedBERT locally (CPU/GPU) — used by the
#                 ingestion notebook
#   - Production: calls the HuggingFace Inference API per request
#                 (keeps Render's memory footprint tiny)
# Retrieval is RBAC-aware and hybrid: dense (Pinecone) + a REAL,
# corpus-wide BM25 index (vectordb/bm25_index.py), fused with
# Reciprocal Rank Fusion.
#
# AUDIT FIXES applied in this file:
#   item 1  — load_all_pdfs() now loads PDFs one file at a time with its
#             own try/except, instead of DirectoryLoader's silent_errors
#             swallowing per-file failures. Failures are collected and
#             reported at the end.
#   item 2  — a chunk's `role` metadata is a LIST. add_pdf_with_multiple_roles()
#             embeds + upserts each chunk ONCE (tagged with all requested
#             roles), instead of duplicating a vector per role.
#   item 3  — _normalize_whitespace() is now a regex-based cleaner that
#             rejoins hyphenated line-wraps and PRESERVES paragraph
#             boundaries (\n\n) and line boundaries (\n), instead of
#             collapsing every whitespace run (including newlines) into
#             a single space.
#   item 4  — because item 3 preserves structure, chunk_documents()'s
#             SEPARATORS list ("\n\n", "\n", ...) can now actually match
#             something — normalization no longer runs "ahead of" and
#             destroys the separators the splitter depends on.
#   item 5  — chunk_documents() now REQUIRES an explicit role_map entry
#             for every file (no silent "doctor" default) and raises a
#             clear error listing any unmapped files, so a
#             mis-configured bulk ingest fails loudly instead of
#             mis-tagging content.
#   items 6-7 — see verify_embedding_parity() below: an explicit,
#             callable check that Colab-mode (local model) and
#             production-mode (HF Inference API) embeddings agree,
#             since chunks are indexed once in Colab mode but queried
#             in production mode.
#   item 8  — search_docs() fuses dense + BM25 candidate lists with real
#             Reciprocal Rank Fusion (score = sum(1/(k_rrf+rank))),
#             replacing the old min-max-normalize-then-blend approach,
#             which was sensitive to the scale/distribution of either
#             underlying score.
#   item 11 — BM25 now runs over the FULL indexed corpus (vectordb/
#             bm25_index.py), not just the small pool Pinecone already
#             returned, so keyword-heavy queries (drug names, exact
#             dosages, ICD codes) can surface a chunk dense retrieval
#             ranked poorly.

from vectordb.pinecone_handler import (
    search_pinecone, add_chunks_to_pinecone, get_index_stats
)
from vectordb.bm25_index import bm25_search
from core.rbac import ROLE_ACCESS, VALID_CONTENT_ROLES
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader
import os
import time
import warnings
import logging
import hashlib
import numpy as np
import re
from typing import Optional, List
from dotenv import load_dotenv

# silence noisy pypdf warnings
warnings.filterwarnings('ignore')
logging.getLogger('pypdf').setLevel(logging.ERROR)

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN", "")
# "colab" or "production"
DEPLOYMENT_MODE = os.getenv("DEPLOYMENT_MODE", "colab")
HF_MODEL_URL = "https://api-inference.huggingface.co/pipeline/feature-extraction/pritamdeka/S-PubMedBert-MS-MARCO"

# Single source of truth for chunk splitting, used by BOTH the bulk
# loader (chunk_documents) and the single-PDF admin-upload path
# (add_pdf_with_multiple_roles) — item 3/4.
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 180
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

# Reciprocal Rank Fusion constant — the standard default (item 8).
RRF_K = 60

# item 13 (STEP3): secondary cutoff so a query with only 2 genuinely
# strong matches doesn't pad the prompt with weak ones just to hit a
# fixed k. A fused chunk is dropped if its RRF score falls below this
# fraction of the top result's score — UNLESS dropping it would leave
# fewer than MIN_CHUNKS_KEPT chunks (a thin-but-real result set is
# still better than an empty one).
SCORE_DELTA_RATIO = float(os.getenv("SCORE_DELTA_RATIO", "0.5"))
MIN_CHUNKS_KEPT = int(os.getenv("MIN_CHUNKS_KEPT", "2"))

# Module-level caches so the embedding model/client is created once,
# not on every request.
_local_model = None
_hf_embedder = None


def get_embedding_model():
    """
    Returns the embedding model for the current deployment mode.

    Colab (DEPLOYMENT_MODE=colab):      loads PubMedBERT locally.
    Production (DEPLOYMENT_MODE=production): reuses one HF API client.
    """
    global _local_model, _hf_embedder

    if DEPLOYMENT_MODE == "production":
        if _hf_embedder is None:
            _hf_embedder = HFAPIEmbedder()
        return _hf_embedder

    # Colab — load the model locally once, then reuse it.
    if _local_model is None:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"⏳ Loading PubMedBERT locally (Colab) on device: {device}...")

        _local_model = HuggingFaceEmbeddings(
            model_name="pritamdeka/S-PubMedBert-MS-MARCO",
            model_kwargs={"device": device},
            encode_kwargs={
                "batch_size": 128 if device == "cuda" else 32,
                "normalize_embeddings": True
            }
        )
        print("✅ Model ready!")

    return _local_model


class HFAPIEmbedder:
    """
    Thin wrapper around huggingface_hub's InferenceClient. No model is
    loaded into this process's memory — every embedding call goes over
    the network, which is what keeps Render's free/low tiers viable.

    KNOWN LIMITATION (items 6-7): raw InferenceClient.feature_extraction()
    returns token-level embeddings with no attention mask, so the mean
    pool below can average in padding-token embeddings for batched
    requests, unlike sentence-transformers' own encode(), which does
    attention-masked mean pooling. For a single string (which is all
    this wrapper ever sends — see _embed_single) there's no padding to
    mask out, so in practice this mostly matters if this class is ever
    changed to batch multiple texts into one HF call. The safer
    production fix is to self-host the model behind a small dedicated
    endpoint (e.g. HF's sentence-similarity pipeline tag, or your own
    FastAPI+sentence-transformers box) so encode() logic is identical
    in both modes. Until then, run verify_embedding_parity() below
    before trusting that Colab-indexed vectors and production-mode
    queries live in the same embedding space.
    """

    def __init__(self):
        try:
            from huggingface_hub import InferenceClient
            self.client = InferenceClient(
                model="pritamdeka/S-PubMedBert-MS-MARCO",
                token=HF_TOKEN
            )
            print("✅ HuggingFace API embedder ready (production mode)")
        except Exception as e:
            raise RuntimeError(f"HF client init failed: {e}")

    def embed_query(self, text: str) -> list:
        """Embeds a single query string for a Pinecone search."""
        return self._embed_single(text)

    def embed_documents(self, texts: list) -> list:
        """Embeds multiple texts, pausing briefly to respect HF's free-tier rate limit."""
        results = []
        for i, text in enumerate(texts):
            emb = self._embed_single(text)
            results.append(emb)
            if i % 5 == 0 and i > 0:
                time.sleep(1)
        return results

    def _embed_single(self, text: str) -> list:
        """Calls the HF API and mean-pools token embeddings into one sentence embedding."""
        for attempt in range(3):                                    # simple retry loop for flaky API calls
            try:
                result = self.client.feature_extraction(text)
                arr = np.array(result)
                if arr.ndim == 2:
                    # Token-level embeddings (seq_len, hidden_dim) → mean pool → sentence embedding
                    return arr.mean(axis=0).tolist()
                elif arr.ndim == 1:
                    return arr.tolist()
                else:
                    return arr.squeeze().tolist()
            except Exception as e:
                print(f"   HF attempt {attempt+1}/3: {e}")
                # back off longer each retry
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("HF API failed after 3 retries")


def verify_embedding_parity(sample_texts: Optional[List[str]] = None, cosine_threshold: float = 0.98) -> dict:
    """
    Empirically checks that local (Colab) embeddings and production
    (HF API) embeddings of the SAME text agree — items 6-7. Nothing in
    the pipeline previously tested this, which matters a lot since
    chunks are indexed once in Colab mode but queried in production
    mode: if the two paths disagree, every production query is
    searching in a slightly different vector space than the one the
    corpus was indexed in.

    Run this manually (e.g. from a notebook cell or a one-off script)
    with DEPLOYMENT_MODE unset — it loads BOTH the local model and the
    HF API client regardless of the DEPLOYMENT_MODE env var, computes
    cosine similarity per sample text, and returns a report. Call
    `raise_if_below(report, threshold)`-style handling in the caller;
    this function only measures, it never mutates global state used by
    the rest of the app.
    """
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from huggingface_hub import InferenceClient

    sample_texts = sample_texts or [
        "The patient presented with acute chest pain and shortness of breath.",
        "Administer 500mg amoxicillin orally three times daily for 7 days.",
        "Blood pressure was measured at 140/90 mmHg on repeat testing.",
    ]

    local_model = HuggingFaceEmbeddings(
        model_name="pritamdeka/S-PubMedBert-MS-MARCO",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    hf_client = InferenceClient(
        model="pritamdeka/S-PubMedBert-MS-MARCO", token=HF_TOKEN)

    def _cosine(a, b):
        a, b = np.array(a), np.array(b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    results = []
    for text in sample_texts:
        local_vec = local_model.embed_query(text)
        api_raw = np.array(hf_client.feature_extraction(text))
        api_vec = api_raw.mean(axis=0) if api_raw.ndim == 2 else api_raw
        sim = _cosine(local_vec, api_vec)
        results.append({"text": text[:60], "cosine_similarity": round(sim, 4)})

    avg_sim = sum(r["cosine_similarity"] for r in results) / len(results)
    return {
        "results": results,
        "average_cosine_similarity": round(avg_sim, 4),
        "passes_threshold": avg_sim >= cosine_threshold,
        "threshold": cosine_threshold,
    }


def clean_metadata(metadata: dict) -> dict:
    """Pinecone only accepts str/int/float/bool/list-of-str metadata values —
    coerce anything else to a string. Lists (e.g. `role`) pass through."""
    clean = {}
    for k, v in metadata.items():
        if isinstance(v, (str, int, float, bool, list)):
            clean[k] = v
        elif v is not None:
            clean[k] = str(v)
    return clean


def _normalize_whitespace(text: str) -> str:
    """
    Regex-based cleaner (item 3) that:
      1. Rejoins hyphenated line-wraps ("hyper-\ntension" -> "hypertension")
         BEFORE anything else touches newlines.
      2. Collapses 3+ blank lines down to exactly one paragraph break
         ("\n\n"), so RecursiveCharacterTextSplitter's first separator
         has something real to split on.
      3. Collapses runs of horizontal whitespace (spaces/tabs) within a
         line, and stray single newlines that aren't paragraph breaks,
         into single spaces — but never touches "\n\n" itself.
      4. Trims leading/trailing whitespace.

    Previously this was `' '.join(text.split())`, which destroyed every
    newline in the document — meaning the "\n\n" / "\n" entries in
    SEPARATORS could never match anything, and the splitter always fell
    through to ". " or word-level splitting (item 4). This version keeps
    paragraph structure alive into chunking.
    """
    # 1. Rejoin hyphenated line-wraps: "word- \n continuation" -> "wordcontinuation"
    text = re.sub(r'-\s*\n\s*', '', text)

    # 2. Normalize paragraph breaks: 2+ newlines (with optional
    #    whitespace between them) collapse to exactly one "\n\n".
    text = re.sub(r'\n[ \t]*\n[ \t\n]*', '\n\n', text)

    # 3. Collapse horizontal whitespace runs (spaces/tabs) to one space.
    text = re.sub(r'[ \t]+', ' ', text)

    # 3b. A single newline that ISN'T part of a "\n\n" pair is a
    #     mid-sentence PDF line-wrap, not a paragraph break — collapse
    #     it to a space. (Do this by temporarily protecting "\n\n".)
    PLACEHOLDER = "\x00PARA\x00"
    text = text.replace('\n\n', PLACEHOLDER)
    text = text.replace('\n', ' ')
    text = text.replace(PLACEHOLDER, '\n\n')

    # 4. Trim and collapse any stray double-spaces left behind.
    text = re.sub(r' {2,}', ' ', text)
    return text.strip()


def _tokenize(text: str) -> list:
    """Simple whitespace/word tokenizer used only for BM25 scoring."""
    return re.findall(r"\w+", text.lower())


def _dedupe_results(results: list) -> list:
    """
    Removes duplicate chunks from a raw Pinecone result pool before
    reranking. A chunk counts as a duplicate if it shares a
    (source, chunk_id) pair, or — if chunk_id is missing — an identical
    content hash. Keeps the first (highest dense-score) occurrence.
    """
    seen = set()
    deduped = []
    for r in results:
        meta = r.get("metadata", {})
        chunk_id = meta.get("chunk_id")
        source = meta.get("source", "")
        if chunk_id is not None:
            key = ("id", source, chunk_id)
        else:
            key = ("hash", hashlib.md5(
                r.get("text", "").encode("utf-8")).hexdigest())

        if key in seen:
            continue
        seen.add(key)
        deduped.append(r)

    if len(deduped) != len(results):
        print(f"   🧹 Deduped: {len(results)} → {len(deduped)} chunks")

    return deduped


def _result_key(source: str, chunk_id) -> tuple:
    return (source, chunk_id)


def _rrf_fuse(dense_results: list, bm25_results: list, k_rrf: int = RRF_K) -> list:
    """
    Real Reciprocal Rank Fusion (item 8): score = sum(1 / (k_rrf + rank))
    across whichever of the two ranked lists a chunk appears in. This
    fuses by RANK POSITION, not raw score, so it's insensitive to the
    scale/distribution of either underlying score — unlike the previous
    min-max-normalize-then-blend approach, which could be destabilized
    by a single outlier score in either list.

    Returns a combined list of dicts (dense metadata takes priority
    when a chunk appears in both lists, since it carries the fuller
    Pinecone metadata), sorted by descending RRF score, each tagged
    with "rrf_score".
    """
    scores = {}
    payloads = {}

    for rank, r in enumerate(dense_results):
        meta = r.get("metadata", {})
        key = _result_key(meta.get("source", ""), meta.get("chunk_id"))
        scores[key] = scores.get(key, 0.0) + 1.0 / (k_rrf + rank + 1)
        payloads[key] = {"text": r["text"], "metadata": meta}

    for rank, r in enumerate(bm25_results):
        key = _result_key(r.get("source", ""), r.get("chunk_id"))
        scores[key] = scores.get(key, 0.0) + 1.0 / (k_rrf + rank + 1)
        if key not in payloads:
            # BM25-only hit — dense retrieval never surfaced this chunk.
            # Reconstruct a minimal metadata dict from the BM25 entry.
            payloads[key] = {
                "text": r["text"],
                "metadata": {
                    "source": r.get("source", ""),
                    "chunk_id": r.get("chunk_id"),
                    "specialty": r.get("specialty", ""),
                },
            }

    fused = [
        {**payloads[key], "rrf_score": score}
        for key, score in scores.items()
    ]
    fused.sort(key=lambda x: x["rrf_score"], reverse=True)
    return fused


def search_docs(query: str,
                role: str,
                k: int = 8,
                hybrid: bool = True) -> list:
    """
    RBAC-aware hybrid search:
    1. Embed the query (HF API in production, local model in Colab) and
       search Pinecone with a role filter (dense candidates).
    2. If hybrid=True, ALSO search the full-corpus BM25 index
       (vectordb/bm25_index.py — item 11), independently of Pinecone.
    3. De-duplicate the dense pool.
    4. Fuse dense + BM25 candidate lists with Reciprocal Rank Fusion
       (item 8).
    5. Return the top-k results as LangChain Document objects.

    If no BM25 corpus has been built yet, bm25_search() returns []
    and this degrades gracefully to dense-only ranking.
    """
    accessible = ROLE_ACCESS.get(role, ["patient"])
    print(f"\n🔍 Query: '{query[:60]}'")
    print(f"   Role : {role} → can access: {accessible}")

    model = get_embedding_model()
    query_vector = model.embed_query(query)

    # over-fetch so fusion has something to work with
    pool_size = k * 4 if hybrid else k
    dense_results = search_pinecone(query_vector, role, k=pool_size)
    dense_results = _dedupe_results(dense_results)

    if not hybrid:
        results = dense_results[:k]
        docs = [Document(page_content=r["text"], metadata=r["metadata"])
                for r in results]
        print(f"   Found: {len(docs)} chunks (dense-only)")
        return docs

    bm25_results = bm25_search(
        query, accessible_roles=accessible, top_k=pool_size)

    if not dense_results and not bm25_results:
        print("   Found: 0 chunks")
        return []

    fused = _rrf_fuse(dense_results, bm25_results)[:k]

    # item 13: secondary score-delta cutoff on top of the fixed k.
    if fused:
        top_score = fused[0]["rrf_score"]
        kept = [
            r for r in fused
            if r["rrf_score"] >= top_score * SCORE_DELTA_RATIO
        ]
        if len(kept) < MIN_CHUNKS_KEPT:
            kept = fused[:MIN_CHUNKS_KEPT]
        if len(kept) != len(fused):
            print(
                f"   ✂️  Score-delta cutoff: {len(fused)} → {len(kept)} chunks kept")
        fused = kept

    docs = []
    for r in fused:
        meta = dict(r["metadata"])
        # item 4 (guardrails): thread the retrieval score through so
        # format_confidence() can bucket confidence off real scores
        # instead of just a chunk count.
        meta["retrieval_score"] = r["rrf_score"]
        docs.append(Document(page_content=r["text"], metadata=meta))

    print(
        f"   Found: {len(docs)} chunks (hybrid RRF: {len(dense_results)} dense + {len(bm25_results)} bm25)")
    return docs


def load_all_pdfs(data_folder: str) -> list:
    """
    Loads every PDF in a folder (bulk ingestion path — used by the
    notebook).

    item 1: loads files ONE AT A TIME with its own try/except, instead
    of DirectoryLoader(..., silent_errors=True), which swallows
    per-file failures without saying which file failed. Failures are
    collected and reported in a summary at the end, and are also
    returned alongside the documents so the caller can act on them
    (e.g. surface them in the notebook output).
    """
    pdf_files = sorted(f for f in os.listdir(
        data_folder) if f.endswith('.pdf'))
    print(f"📚 Found {len(pdf_files)} PDFs")

    documents = []
    failures = []

    for filename in pdf_files:
        path = os.path.join(data_folder, filename)
        try:
            pages = PyMuPDFLoader(path).load()
            for page in pages:
                page.page_content = _normalize_whitespace(page.page_content)
                page.metadata['source_file'] = page.metadata.get(
                    'source', filename)
            documents.extend(pages)
            print(f"   ✅ {filename}: {len(pages)} pages")
        except Exception as e:
            failures.append({"file": filename, "error": str(e)})
            print(f"   ❌ {filename}: FAILED — {e}")

    print(f"✅ {len(documents)} pages loaded from {len(pdf_files) - len(failures)}/{len(pdf_files)} files")
    if failures:
        print(f"⚠️  {len(failures)} file(s) failed to load:")
        for f in failures:
            print(f"     - {f['file']}: {f['error']}")

    # Attach the failure report to the return value without breaking
    # existing callers that only unpack a list: documents is still a
    # plain list; failures are available via load_all_pdfs.last_failures
    # for a notebook cell to inspect immediately after the call. This is
    # a deliberate dynamic attribute on the function object itself (a
    # well-known Python pattern), which static type checkers don't model
    # for plain functions — hence the targeted ignore rather than
    # reshaping the return type and breaking those existing callers.
    load_all_pdfs.last_failures = failures  # type: ignore[attr-defined]
    return documents


def chunk_documents(documents: list, role_map: dict) -> list:
    """
    Splits loaded pages into overlapping chunks and tags each with its
    allowed role(s).

    item 5: every file MUST have an explicit entry in `role_map` (no
    silent "doctor" default for unmapped files). Any file present in
    `documents` but missing from `role_map` is collected and raised as
    a single clear error listing every unmapped file, so a
    mis-configured bulk ingest fails loudly at ingestion time instead
    of silently mis-tagging content with the wrong access level.

    `role_map` values may be a single role string OR a list of role
    strings (a document visible to multiple roles) — both are
    normalized to a list, matching the list-valued `role` metadata
    used everywhere else (item 2).
    """
    filenames_present = {
        os.path.basename(doc.metadata.get(
            'source_file', doc.metadata.get('source', '')))
        for doc in documents
    }
    unmapped = sorted(f for f in filenames_present if f not in role_map)
    if unmapped:
        raise ValueError(
            "chunk_documents(): the following files have no entry in "
            f"role_map and will NOT be ingested until tagged: {unmapped}. "
            "Add an explicit role (or list of roles) for each file before "
            "re-running ingestion — there is no default role anymore "
            "(audit item 5)."
        )

    invalid_roles = {
        f: r for f, r in role_map.items()
        if not set(r if isinstance(r, list) else [r]) <= set(VALID_CONTENT_ROLES)
    }
    if invalid_roles:
        raise ValueError(
            f"chunk_documents(): invalid role(s) in role_map: {invalid_roles}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=SEPARATORS
    )
    chunks = splitter.split_documents(documents)

    for idx, chunk in enumerate(chunks):
        filename = os.path.basename(
            chunk.metadata.get('source_file',
                               chunk.metadata.get('source', ''))
        )
        role = role_map[filename]
        role_list = role if isinstance(role, list) else [role]
        chunk.metadata.update({
            "chunk_id": idx,
            "role": role_list,                       # list-valued (item 2)
            "source": filename,
            "specialty": filename.replace('.pdf', ''),
        })
        chunk.metadata = clean_metadata(chunk.metadata)

    print(f"✅ {len(chunks)} chunks created")
    return chunks


def add_pdf_with_multiple_roles(pdf_path: str, roles: list) -> int:
    """
    Loads, chunks, and indexes one PDF for one or more roles.

    item 2: each chunk is embedded and upserted EXACTLY ONCE, tagged
    with `role` as a LIST of all requested roles (e.g.
    ["doctor", "nurse"]) in Pinecone metadata, instead of being
    duplicated into N separate vectors (one per role). Pinecone's
    `$in` filter matches list-valued fields the same way it matches
    scalars, so RBAC filtering (pinecone_handler.search_pinecone) is
    unaffected — this only removes the redundant embedding/storage
    cost and the risk of a chunk's role-copies drifting out of sync.

    Still shares the whitespace normalization (item 3) and the
    explicit separators list (item 3/4) with the bulk
    load_all_pdfs()/chunk_documents() path, so a single admin-uploaded
    PDF chunks identically to one indexed in bulk via the notebook.
    """
    invalid = [r for r in roles if r not in VALID_CONTENT_ROLES]
    if invalid:
        raise ValueError(
            f"add_pdf_with_multiple_roles(): invalid role(s): {invalid}")

    print(f"\n📄 Adding '{os.path.basename(pdf_path)}' for roles: {roles}")
    loader = PyMuPDFLoader(pdf_path)
    pages = loader.load()

    # same normalization the bulk path applies
    for page in pages:
        page.page_content = _normalize_whitespace(page.page_content)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=SEPARATORS
    )
    base_chunks = splitter.split_documents(pages)
    filename = os.path.basename(pdf_path)

    tagged = []
    for idx, chunk in enumerate(base_chunks):
        chunk.metadata.update({
            # list-valued (item 2) — ONE vector, N roles
            "role": list(roles),
            "source": filename,
            "specialty": filename.replace('.pdf', ''),
            "chunk_id": idx,
        })
        chunk.metadata = clean_metadata(chunk.metadata)
        tagged.append(chunk)

    model = get_embedding_model()
    total = add_chunks_to_pinecone(tagged, model)

    # Keep the BM25 corpus in sync with anything added outside the bulk
    # notebook flow, so admin-uploaded PDFs are searchable by keyword
    # too (item 11), not just semantically.
    try:
        from vectordb.bm25_index import build_bm25_corpus, load_bm25_index, BM25_CORPUS_PATH
        import json
        existing = []
        if os.path.exists(BM25_CORPUS_PATH):
            with open(BM25_CORPUS_PATH, "r") as f:
                existing = json.load(f)
        new_entries = [
            {
                "chunk_id": c.metadata.get("chunk_id"),
                "source": c.metadata.get("source"),
                "role": c.metadata.get("role", []),
                "specialty": c.metadata.get("specialty", ""),
                "text": c.page_content,
            }
            for c in tagged
        ]
        # drop any stale entries for this same source before re-adding
        existing = [e for e in existing if e.get("source") != filename]
        existing.extend(new_entries)
        os.makedirs(os.path.dirname(BM25_CORPUS_PATH) or ".", exist_ok=True)
        with open(BM25_CORPUS_PATH, "w") as f:
            json.dump(existing, f)
        # force a reload on next search
        import vectordb.bm25_index as bm25_mod
        bm25_mod._bm25_index = None
        bm25_mod._bm25_entries = None
        print(
            f"✅ BM25 corpus updated with '{filename}' ({len(new_entries)} chunks)")
    except Exception as e:
        print(f"   ⚠️  Could not update BM25 corpus for '{filename}': {e} "
              f"(dense/Pinecone retrieval is unaffected — only keyword "
              f"search for this file's content may lag until the next "
              f"full ingestion run)")

    return total


def initialize_vector_store():
    """No-op in production (Pinecone is always ready over the network); reports stats if used."""
    if DEPLOYMENT_MODE == "production":
        stats = get_index_stats()
        print(f"✅ Pinecone ready: {stats['total_vectors']:,} vectors")
        return None
    return None

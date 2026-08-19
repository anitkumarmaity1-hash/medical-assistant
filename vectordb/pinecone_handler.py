# vectordb/pinecone_handler.py
# All direct Pinecone operations: connecting, creating the index,
# searching with RBAC filters, and adding new vectors.
#
# This project stores vectors in Pinecone ONLY. Embeddings produced by
# the notebook or by add_pdf_with_multiple_roles() are upserted straight
# into Pinecone — there is no local FAISS index at any point in this
# pipeline anymore (see the ingestion notebook for the load → chunk →
# embed → upsert flow).

import os
import time
import hashlib
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from core.rbac import ROLE_ACCESS  # single source of truth (core/rbac.py)

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
# Default matches .env.example — keeps this typed as `str` (not
# `Optional[str]`) for every call below that requires a real index name,
# while PINECONE_API_KEY deliberately has no default: a missing key
# should fail loudly the first time Pinecone is actually called, not be
# silently papered over.
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "medical-assistant")
# PubMedBERT embedding size
DIMENSION = 768
# vectors per upsert call
BATCH_SIZE = 100

# cached Pinecone client
_pc = None
# cached Pinecone index handle
_index = None


def get_pinecone_index():
    """Returns a connected Pinecone index, reusing the client/index across calls."""
    global _pc, _index
    if _index is None:
        _pc = Pinecone(api_key=PINECONE_API_KEY)
        _index = _pc.Index(PINECONE_INDEX)
    return _index


def create_index_if_missing():
    """Creates the Pinecone index on first run. Safe to call repeatedly."""
    pc = Pinecone(api_key=PINECONE_API_KEY)

    existing = [i.name for i in pc.list_indexes()]
    if PINECONE_INDEX in existing:
        print(f"✅ Index '{PINECONE_INDEX}' already exists")
        return

    print(f"⏳ Creating index '{PINECONE_INDEX}'...")
    pc.create_index(
        name=PINECONE_INDEX,
        dimension=DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

    # Poll until the index reports ready before returning.
    while not pc.describe_index(PINECONE_INDEX).status["ready"]:
        print("   Waiting for index to be ready...")
        time.sleep(2)

    print(f"✅ Index created!")


def search_pinecone(query_vector: list, role: str, k: int = 8) -> list:
    """
    Searches Pinecone with a role-based metadata filter, so a query
    only ever returns chunks that role is allowed to see.
    Returns a list of {"text", "metadata", "score"} dicts.
    """
    accessible = ROLE_ACCESS.get(
        role, ["patient"])                # default to least privilege
    index = get_pinecone_index()

    results = index.query(
        vector=query_vector,
        top_k=k,
        # server-side RBAC filter
        filter={"role": {"$in": accessible}},
        include_metadata=True
    )

    docs = []
    for match in results.matches:
        if match.score < 0.35:                                    # drop low-relevance noise
            continue
        # Pinecone's SDK types match.metadata as Optional — a match
        # should always carry the metadata we upserted, but guard
        # against the type-level possibility rather than assume it.
        metadata = match.metadata or {}
        docs.append({
            "text": metadata.get("text", ""),
            "metadata": metadata,
            "score": match.score
        })

    return docs


def _stable_vector_id(chunk_metadata: dict, content: str, seq: int) -> str:
    """
    Deterministic vector id: same (source, role, chunk_id) upserted
    again produces the SAME Pinecone id, so re-running ingestion on an
    unchanged PDF overwrites the old vector instead of duplicating it.
    Falls back to a content hash if chunk_id is missing.
    """
    source = chunk_metadata.get("source", "unknown")
    role = chunk_metadata.get("role", "unknown")
    chunk_id = chunk_metadata.get("chunk_id")
    if chunk_id is None:
        chunk_id = hashlib.md5(content.encode("utf-8")).hexdigest()[:12]
    return f"{source}_{role}_{chunk_id}_{seq}"


def add_chunks_to_pinecone(chunks: list, embedding_model) -> int:
    """
    Embeds a list of LangChain Document chunks and upserts them into
    Pinecone. Used both for the initial PDF load (notebook) and for
    admin uploads (add_pdf_with_multiple_roles).
    """
    index = get_pinecone_index()
    total = len(chunks)
    upserted = 0

    print(f"\n💾 Adding {total} chunks to Pinecone...")

    for i in range(0, total, BATCH_SIZE):
        batch_chunks = chunks[i: i + BATCH_SIZE]
        texts = [c.page_content for c in batch_chunks]

        embeddings = embedding_model.embed_documents(
            texts)         # one API/model call per batch

        vectors = []
        for j, (chunk, emb) in enumerate(zip(batch_chunks, embeddings)):
            metadata = dict(chunk.metadata)
            # store the text itself for retrieval
            metadata["text"] = chunk.page_content[:1500]
            clean_meta = {
                k: v for k, v in metadata.items()
                # Pinecone only accepts these types
                if isinstance(v, (str, int, float, bool, list))
            }
            vectors.append({
                # deterministic id — re-ingesting the same PDF overwrites,
                # it doesn't duplicate
                "id": _stable_vector_id(metadata, chunk.page_content, i + j),
                "values": emb,
                "metadata": clean_meta
            })

        index.upsert(vectors=vectors)
        upserted += len(batch_chunks)
        print(f"   Batch {i//BATCH_SIZE + 1}: {upserted}/{total} done")
        # be gentle with API rate limits
        time.sleep(0.5)

    print(f"✅ {upserted} chunks added to Pinecone!")
    return upserted


def get_index_stats() -> dict:
    """Returns current Pinecone index statistics (vector count, dimension, etc.)."""
    index = get_pinecone_index()
    stats = index.describe_index_stats()
    return {
        "total_vectors": stats.total_vector_count,
        "dimension": stats.dimension,
        "index_fullness": stats.index_fullness,
        "namespaces": stats.namespaces,
    }

# Marks 'vectordb' as a Python package and re-exports the functions
# other modules need most often.
#
# NOTE: bm25_handler.py has been removed — it was a fully dead,
# entirely-commented-out standalone BM25-over-FAISS index, superseded
# long ago by the query-time hybrid reranking inside search_docs()
# below (which builds a throwaway BM25Okapi over just the retrieved
# candidate pool).
from .vector_handler import (
    search_docs,
    add_pdf_with_multiple_roles,
    get_embedding_model
)
from .pinecone_handler import (
    get_index_stats,
    create_index_if_missing
)

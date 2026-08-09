# core/rbac.py
# Single source of truth for role-based access control.
# Previously ROLE_ACCESS lived only in vectordb/pinecone_handler.py,
# while vectordb/vector_handler.py imported it (and VALID_CONTENT_ROLES)
# from here — a module that never existed. That made every import of
# vector_handler.py fail with ModuleNotFoundError, taking down chat_handler
# and main.py with it. Centralizing here removes the duplicate/drifting
# copy and fixes the crash.

# role -> roles it may retrieve content for (used at query time)
ROLE_ACCESS = {
    "admin": ["admin", "doctor", "nurse", "patient"],
    "doctor": ["doctor", "nurse", "patient"],
    "nurse": ["nurse", "patient"],
    "patient": ["patient"],
}

# roles a document/chunk may be tagged with at ingestion time
VALID_CONTENT_ROLES = set(ROLE_ACCESS.keys())
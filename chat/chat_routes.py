# chat/chat_routes.py
# HTTP routes for chat + admin PDF upload.
#
# CHANGED: both routes are now protected by a JWT bearer token
# (core/security.get_current_user / require_admin) instead of
# re-verifying username+password in the request body on every call.
# ChatRequest also carries an optional session_id so the client can
# maintain a real multi-turn conversation (item 6).

import os
from fastapi import APIRouter, HTTPException, Request, status, UploadFile, File, Form, Depends
from pydantic import BaseModel
from typing import Optional, Dict, Any
from database.db_handler import get_user_sessions, get_full_session
from chat.chat_handler import chat
from core.limiter import limiter
from core.security import get_current_user, require_admin

router = APIRouter(tags=["Chat & Upload"])

# 20 MB cap on uploaded PDFs
MAX_UPLOAD_SIZE_BYTES = 20 * 1024 * 1024


class ChatRequest(BaseModel):
    question: str
    # Omit on the first message of a new conversation; the server will
    # generate one and return it for the client to reuse on later turns.
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    sources: list
    role: str
    chunks: int
    username: str
    is_emergency: bool
    session_id: str
    is_medical: bool
    reasoning: str = ""
    # AUDIT FIX (STEP4 items 14-15): this field was silently DROPPED by
    # the response model before — chat_handler.chat() always returned a
    # "quality" key (a dict when judged, or explicit None when the judge
    # was skipped/disabled), but ChatResponse never declared it, so
    # FastAPI's response_model filtering discarded it, and a frontend
    # could never distinguish "judged and passed," "judged and
    # failed-but-shown-anyway," and "judge unavailable/disabled" — all
    # three looked identical (absent). Optional[Dict] defaulting to None
    # preserves that three-state signal end to end.
    quality: Optional[Dict[str, Any]] = None


@router.post("/chat", response_model=ChatResponse)
# throttle per-IP chat requests
@limiter.limit("20/minute")
def ask_question(request: Request, body: ChatRequest,
                 user: dict = Depends(get_current_user)):
    """
    Authenticated chat endpoint (JWT bearer token required).

    Flow:
    1. Identity + role come from the verified JWT — no per-request DB hit
    2. Search Pinecone with a role filter
    3. Generate an answer with the LLM (explicit chain-of-thought,
       multi-turn history, live quality gate)
    4. Return a role-appropriate answer + the session_id to keep using
    """
    if not body.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty."
        )

    result = chat(
        question=body.question,
        role=user["role"],
        username=user["username"],
        session_id=body.session_id
    )

    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "role": result["role"],
        "chunks": result["chunks"],
        "username": user["username"],
        "is_emergency": result.get("is_emergency", False),
        "session_id": result["session_id"],
        "is_medical": result.get("is_medical", True),
        "reasoning": result.get("reasoning", ""),
        "quality": result.get("quality")
    }

@router.get("/chat/sessions")
def list_chat_sessions(user: dict = Depends(get_current_user)):
    """Lists the current user's past conversation threads."""
    return {"sessions": get_user_sessions(user["username"])}


@router.get("/chat/sessions/{session_id}")
def get_chat_session(session_id: str, user: dict = Depends(get_current_user)):
    """Full transcript of one of the current user's threads, for resuming it."""
    turns = get_full_session(session_id, user["username"])
    if turns is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"session_id": session_id, "turns": turns}

@router.post("/upload", tags=["Upload"])
@limiter.limit("5/minute")
async def upload_document(
    request: Request,
    role_tag: str = Form(...),
    file: UploadFile = File(...),
    admin: dict = Depends(require_admin)
):
    """
    Admin-only endpoint (JWT bearer token, role=admin required) to
    upload a new medical PDF: saves it to data/ and indexes it into
    Pinecone immediately.
    """
    # FastAPI types UploadFile.filename as Optional[str] — a multipart
    # request can genuinely omit it. Reject that case explicitly instead
    # of letting .endswith() raise on None further down.
    if not file.filename or not file.filename.endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported."
        )

    # Validate the requested access role
    valid_roles = ["admin", "doctor", "nurse", "patient"]
    if role_tag not in valid_roles:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"role_tag must be one of: {valid_roles}"
        )

    # Enforce size limit, then persist the file to disk
    content = await file.read()
    if len(content) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large. Max size is {MAX_UPLOAD_SIZE_BYTES // (1024*1024)} MB."
        )

    # AUDIT FIX: file.filename is client-supplied. os.path.basename()
    # strips any directory components (../, absolute paths like
    # "/etc/passwd" which os.path.join would otherwise let silently
    # override the "data" prefix). Reject anything that still looks
    # unsafe after stripping rather than silently rewriting it.
    safe_filename = os.path.basename(file.filename)
    if not safe_filename or safe_filename in (".", "..") or not safe_filename.endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename."
        )

    os.makedirs("data", exist_ok=True)
    save_path = os.path.join("data", safe_filename)

    with open(save_path, "wb") as f:
        f.write(content)

    # Embed + upsert into the existing Pinecone index
    from vectordb.vector_handler import add_pdf_with_multiple_roles
    try:
        add_pdf_with_multiple_roles(
            pdf_path=save_path,
            roles=[role_tag]
        )
        return {
            "message": f"✅ '{safe_filename}' uploaded and indexed!",
            "role_tag": role_tag,
            "uploaded_by": admin["username"]
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process PDF: {str(e)}"
        )
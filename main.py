# main.py
# FastAPI entrypoint: wires up routers, CORS, rate limiting, an optional
# site-wide Basic Auth gate, and a /health diagnostic endpoint.
#
# This backend is now called by a separate Streamlit frontend
# (streamlit_app.py) via HTTP + JWT bearer tokens, rather than serving
# the UI itself — see streamlit_app.py and render.yaml for the two-service
# deployment layout (item 14).

# read environment variables (secrets, config)
import os
# decode the "Authorization: Basic ..." header
import base64
# constant-time string comparison (timing-attack safe)
import secrets
from fastapi import FastAPI, Request
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
# lets us hook startup/shutdown logic into FastAPI
from contextlib import asynccontextmanager
# /auth/signup, /auth/login, /auth/admin-login
from auth.auth_routes import router as auth_router
from chat.chat_routes import router as chat_router          # /chat, /upload
# rate limiter: every route decorated with @limiter.limit(...) needs
# this wired into the app (state + middleware + exception handler) or
# it raises an unhandled AttributeError the instant that route is hit
# — see the FIX block below main.py's app.add_middleware(CORSMiddleware...)
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from core.limiter import limiter


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs once when the server starts, and once when it shuts down.
    Kept deliberately light in production — no heavy model loading here.
    Pinecone is reachable over the network at any time; HuggingFace
    embeddings are called per-request via API, not loaded into RAM.
    """
    mode = os.getenv("DEPLOYMENT_MODE",
                     "colab")             # "colab" or "production"
    print(f"\n✅ MediAssist API starting in {mode.upper()} mode")

    try:
        from vectordb.pinecone_handler import get_index_stats
        stats = get_index_stats()
        print(f"✅ Pinecone connected: {stats['total_vectors']:,} vectors")
    except Exception as e:
        print(f"⚠️  Pinecone check failed: {e}")

    if not os.getenv("JWT_SECRET_KEY"):
        print(
            "⚠️  JWT_SECRET_KEY is not set — /auth/login and /auth/admin-login will fail!")

    # server runs while suspended here
    yield
    print("👋 Shutting down...")


app = FastAPI(
    title="RBAC Medical Chatbot API",
    version="2.0.0",
    lifespan=lifespan
)

# FIX: every route in auth_routes.py / chat_routes.py is decorated with
# @limiter.limit(...), but that decorator only works if the SAME limiter
# instance is registered on app.state, its middleware is installed, and
# a handler exists for the RateLimitExceeded it raises. None of that was
# done before — core/limiter.py built the Limiter object, but nothing
# ever attached it to `app`. The result: the very first request to any
# rate-limited endpoint (signup, login, admin-login, refresh, logout,
# chat, upload) raised an uncaught AttributeError, which Starlette's
# default handler turns into a plain-text (non-JSON) 500 response. The
# Streamlit frontend then called resp.json() on that plain-text body and
# crashed with "JSONDecodeError: Expecting value: line 1 column 1 (char 0)"
# — exactly the error reported at login/signup.
app.state.limiter = limiter
# This is slowapi's own documented, standard integration pattern
# (https://slowapi.readthedocs.io). Starlette's ExceptionHandler stub is
# typed for a generic Exception while slowapi's handler is typed
# specifically to RateLimitExceeded, so the type checker flags a
# mismatch that doesn't exist at runtime — hence the targeted ignore.
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]
app.add_middleware(SlowAPIMiddleware)

# ─── Site-wide Basic Auth gate (for private beta testing) ───────────
# Set SITE_USERNAME / SITE_PASSWORD in env to enable this gate.
# If either is unset, the gate is skipped entirely (fully public).
SITE_USERNAME = os.getenv("SITE_USERNAME")
SITE_PASSWORD = os.getenv("SITE_PASSWORD")


@app.middleware("http")
async def site_basic_auth(request: Request, call_next):
    """Every incoming request passes through here first."""
    if not SITE_USERNAME or not SITE_PASSWORD:
        # gate disabled if not configured
        return await call_next(request)

    # Let CORS preflight through unauthenticated — browsers never attach
    # credentials to an OPTIONS request, so gating it just breaks Streamlit's
    # cross-origin calls to this API.
    if request.method == "OPTIONS":
        return await call_next(request)

    site_header = request.headers.get("X-Site-Auth", "")
    user, _, pwd = site_header.partition(":")
    if secrets.compare_digest(user, SITE_USERNAME) and \
            secrets.compare_digest(pwd, SITE_PASSWORD):
        return await call_next(request)

    return Response(
        status_code=401,
        headers={"WWW-Authenticate": "Basic realm=\"MediAssist Beta\""},
        content="Authentication required."
    )


# ─── CORS — allow the Streamlit frontend (or any client) to call this API ───
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# Defense-in-depth: Starlette's built-in fallback for an unhandled
# exception returns a plain-text body, not JSON. Every route in this
# app returns JSON (and the frontend always calls resp.json()), so any
# *future* uncaught bug would reproduce the same crash the limiter bug
# just caused. This guarantees a JSON body no matter what breaks.
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    print(f"❌ Unhandled error on {request.method} {request.url.path}: {exc!r}")
    return Response(
        status_code=500,
        media_type="application/json",
        content='{"detail": "Internal server error. Please try again."}',
    )


# mounts /auth/* endpoints
app.include_router(auth_router)
# mounts /chat and /upload endpoints
app.include_router(chat_router)


@app.get("/", tags=["Health"])
def root():
    """API root — the chat UI now lives in the separate Streamlit app."""
    return {"service": "RBAC Medical Chatbot API", "status": "ok", "docs": "/docs"}


@app.get("/health", tags=["Health"])
async def health_check():
    """
    Verifies every external dependency is reachable.
    Visit https://your-api.onrender.com/health after deploying.
    """
    status_report = {"deployment_mode": os.getenv("DEPLOYMENT_MODE", "colab")}

    # Pinecone connectivity + vector count
    try:
        from vectordb.pinecone_handler import get_index_stats
        stats = get_index_stats()
        status_report["pinecone"] = f"✅ {stats['total_vectors']:,} vectors"
    except Exception as e:
        status_report["pinecone"] = f"❌ {e}"

    # MongoDB connectivity
    try:
        from database.db_handler import get_database
        get_database()
        status_report["mongodb"] = "✅ connected"
    except Exception as e:
        status_report["mongodb"] = f"❌ {e}"

    # HuggingFace embedding API/model reachability
    try:
        from vectordb.vector_handler import get_embedding_model
        model = get_embedding_model()
        vec = model.embed_query("test")
        status_report["embeddings"] = f"✅ {len(vec)} dimensions"
    except Exception as e:
        status_report["embeddings"] = f"❌ {e}"

    # Groq (LLM) key presence — doesn't spend a token, just checks config
    groq_key = os.getenv("GROQ_API_KEY", "")
    status_report["groq"] = "✅ key set" if groq_key else "❌ key missing"

    # JWT signing key presence
    status_report["jwt"] = "✅ configured" if os.getenv(
        "JWT_SECRET_KEY") else "❌ JWT_SECRET_KEY missing"

    status_report["live_judge"] = (
        "✅ enabled" if os.getenv(
            "ENABLE_LIVE_JUDGE", "true").lower() == "true" else "⏸️ disabled"
    )

    return status_report
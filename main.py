# main.py
# FastAPI entrypoint: wires up routers, CORS, rate limiting, an optional
# site-wide Basic Auth gate, and a /health diagnostic endpoint.
#
# This backend is now called by a separate Streamlit frontend
# (streamlit_app.py) via HTTP + JWT bearer tokens, rather than serving
# the UI itself — see streamlit_app.py and render.yaml for the two-service
# deployment layout (item 14).

import os                                                  # read environment variables (secrets, config)
import base64                                              # decode the "Authorization: Basic ..." header
import secrets                                             # constant-time string comparison (timing-attack safe)
from fastapi import FastAPI, Request
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager                 # lets us hook startup/shutdown logic into FastAPI
from auth.auth_routes import router as auth_router          # /auth/signup, /auth/login, /auth/admin-login
from chat.chat_routes import router as chat_router          # /chat, /upload


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs once when the server starts, and once when it shuts down.
    Kept deliberately light in production — no heavy model loading here.
    Pinecone is reachable over the network at any time; HuggingFace
    embeddings are called per-request via API, not loaded into RAM.
    """
    mode = os.getenv("DEPLOYMENT_MODE", "colab")             # "colab" or "production"
    print(f"\n✅ MediAssist API starting in {mode.upper()} mode")

    try:
        from vectordb.pinecone_handler import get_index_stats
        stats = get_index_stats()
        print(f"✅ Pinecone connected: {stats['total_vectors']:,} vectors")
    except Exception as e:
        print(f"⚠️  Pinecone check failed: {e}")

    if not os.getenv("JWT_SECRET_KEY"):
        print("⚠️  JWT_SECRET_KEY is not set — /auth/login and /auth/admin-login will fail!")

    yield                                                    # server runs while suspended here
    print("👋 Shutting down...")


app = FastAPI(
    title="RBAC Medical Chatbot API",
    version="2.0.0",
    lifespan=lifespan
)

# ─── Site-wide Basic Auth gate (for private beta testing) ───────────
# Set SITE_USERNAME / SITE_PASSWORD in env to enable this gate.
# If either is unset, the gate is skipped entirely (fully public).
SITE_USERNAME = os.getenv("SITE_USERNAME")
SITE_PASSWORD = os.getenv("SITE_PASSWORD")


@app.middleware("http")
async def site_basic_auth(request: Request, call_next):
    """Every incoming request passes through here first."""
    if not SITE_USERNAME or not SITE_PASSWORD:
        return await call_next(request)                      # gate disabled if not configured

    # Let CORS preflight through unauthenticated — browsers never attach
    # credentials to an OPTIONS request, so gating it just breaks Streamlit's
    # cross-origin calls to this API.
    if request.method == "OPTIONS":
        return await call_next(request)

    auth_header = request.headers.get("Authorization")
    if auth_header and auth_header.startswith("Basic "):
        try:
            decoded = base64.b64decode(auth_header[6:]).decode("utf-8")
            user, _, pwd = decoded.partition(":")
            # secrets.compare_digest avoids leaking timing information
            if secrets.compare_digest(user, SITE_USERNAME) and \
                    secrets.compare_digest(pwd, SITE_PASSWORD):
                return await call_next(request)                # credentials OK — continue to the route
        except Exception:
            pass                                               # fall through to 401 below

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

app.include_router(auth_router)                               # mounts /auth/* endpoints
app.include_router(chat_router)                                # mounts /chat and /upload endpoints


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
    status_report["jwt"] = "✅ configured" if os.getenv("JWT_SECRET_KEY") else "❌ JWT_SECRET_KEY missing"

    status_report["live_judge"] = (
        "✅ enabled" if os.getenv("ENABLE_LIVE_JUDGE", "true").lower() == "true" else "⏸️ disabled"
    )

    return status_report

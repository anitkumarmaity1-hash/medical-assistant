# MediAssist — RBAC Medical Chatbot (v2 rebuild)

[![CI/CD](https://github.com/anitkumarmaity1-hash/medical-assistant/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/anitkumarmaity1-hash/medical-assistant/actions/workflows/ci-cd.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Deployed on Render](https://img.shields.io/badge/deployed-render.com-46E3B7.svg)](https://render.com)

Rebuilt from the original codebase + audit. This README maps every change
back to the instruction that requested it, and covers setup/deployment.

## What changed, mapped to your instructions

| # | Instruction | Where | What changed |
|---|---|---|---|
| 1 | No FAISS, embed straight to Pinecone | `vectordb/pinecone_handler.py`, notebook | Already true at runtime in the old code — confirmed and documented. The new ingestion notebook (`Load_Chunk_Embed_Pinecone_and_Launch_Server.ipynb`) embeds each chunk and upserts it **directly into Pinecone**, no local vector store at any point. |
| 2 | Whitespace normalization inconsistency | `vectordb/vector_handler.py` | Added one shared `_normalize_whitespace()` helper, called by both `load_all_pdfs()` **and** `add_pdf_with_multiple_roles()`. |
| 3 | Missing explicit separators on single-PDF path | `vectordb/vector_handler.py` | `add_pdf_with_multiple_roles()` now splits with the same explicit `SEPARATORS = ["\n\n", "\n", ". ", " ", ""]` (and `CHUNK_SIZE`/`CHUNK_OVERLAP`) constants used by the bulk `chunk_documents()` path. |
| 4 | No TTL/size limit on expansion cache | `chat/chat_handler.py` (`BoundedTTLCache`) | Replaced the unbounded JSON dict cache with an LRU+TTL cache (default: 500 entries, 7-day TTL), still snapshotted to `cache/expansion_cache.json`. Also applied the same "bounded, self-cleaning" idea to conversation history via a MongoDB TTL index (24h default). |
| 5 | New Groq client on every call | `core/groq_client.py` | One shared, cached `Groq` client for the whole process, used by `chat_handler.py`, `live_judge.py`, and the notebook. |
| 6 | No conversation history | `database/db_handler.py`, `chat/chat_handler.py`, `chat/chat_routes.py`, `streamlit_app.py` | Added a `conversations` collection (session_id + Q/A + timestamp), a `session_id` in `ChatRequest`/`ChatResponse`, and a bounded history (last 3 turns by default) injected into the prompt. The Streamlit app keeps `session_id` in `st.session_state` and reuses it turn to turn. |
| 7 | CoT was only an instruction, not explicit | `chat/chat_handler.py` (`build_cot_prompt`, `parse_cot_response`) | The model is now required to emit `###REASONING###` then `###FINAL_ANSWER###` as literal markers. The response is split into a real `reasoning` string and a `final_answer` string — reasoning is an inspectable artifact (visible to doctor/admin in the UI), not just baked silently into the answer. |
| 8 | Non-medical query notice | `chat/chat_handler.py` (`expand_and_classify_query`), `chat/guardrails.py` (`NON_MEDICAL_NOTICE`) | The query-expansion Groq call now also classifies `is_medical: true/false` in the **same** call (no extra API cost). If false, the banner *"This is not my work — my knowledge base contains only medical knowledge"* is prepended, and the pipeline still runs retrieval/generation in case something relevant turns up. |
| 9 | Faithfulness verifier built but disconnected | `chat/chat_handler.py` Step 9 | `evaluation/live_judge.judge_answer()` is now called on every medical answer, and `build_regeneration_prompt()` is used for one capped retry if the answer fails. |
| 10 | Want live judge, not offline/batch | `evaluation/` | Removed `evaluator.py`, `run_evaluation.py`, `test_dataset.py`, and the old `eval_results_*.json` artifacts (the offline/batch judge). `live_judge.py` is the only judge now, and it runs inline in `chat()`, not as a separate batch job. |
| 11 | No dedup of retrieved chunks | `vectordb/vector_handler.py` (`_dedupe_results`) | `search_docs()` de-duplicates the Pinecone result pool by `(source, chunk_id)` — falling back to a content hash — before BM25 reranking and before returning results. |
| 12 | No JWT — stateless per-request password re-verification | `auth/jwt_handler.py`, `core/security.py`, `auth/auth_routes.py`, `chat/chat_routes.py` | `/auth/login` and `/auth/admin-login` now issue a signed JWT. `/chat` and `/upload` require `Authorization: Bearer <token>` (`core/security.get_current_user` / `require_admin`) instead of a `username`+`password` body on every call. `auth_handler.authenticate_user()` (the old per-request re-verifier) is removed — it's no longer called anywhere. |
| 13 | Free-tier API/token budget | Everywhere | Expansion+classification merged into 1 call; Groq client reused; live judge is 1 call, toggle with `ENABLE_LIVE_JUDGE=false`; regeneration capped at exactly 1 retry; conversation history capped at last 3 turns and truncated to 300 chars each in the prompt; expansion cache bounded so it can't grow unbounded. |
| 14 | Streamlit + Render.com free tier | `streamlit_app.py`, `render.yaml`, `Procfile` / `Procfile.streamlit` | New Streamlit frontend (`streamlit_app.py`) replaces `frontend/index.html`. `main.py` is now an API-only FastAPI backend (`/`, `/health`, `/auth/*`, `/chat`, `/upload`). `render.yaml` deploys **two** free Render web services: `mediassist-api` (FastAPI) and `mediassist-streamlit` (Streamlit), talking to each other over `API_BASE_URL`. |

## Files removed (no longer needed)

- `frontend/index.html` — replaced by `streamlit_app.py`
- `vectordb/bm25_handler.py` — was 100% commented-out dead code (old FAISS-era standalone BM25 index), fully superseded by the query-time hybrid rerank already in `vector_handler.search_docs()`
- `evaluation/evaluator.py`, `evaluation/run_evaluation.py`, `evaluation/test_dataset.py`, `evaluation/eval_results_*.json` — the offline/batch judge, replaced by the now-wired-in live judge (item 10)
- `Pinecone_Deployment.ipynb`, `LAUNCH_SERVER.ipynb`, `Load_PDFs_and_Launch_Server.ipynb`, `run_medical_chatbot.ipynb`, `rbac_medical_chatbot.ipynb` — consolidated into the one notebook you asked for: `Load_Chunk_Embed_Pinecone_and_Launch_Server.ipynb`
- `replacements.txt` — an artifact of the historical exposed-API-key git-history scrub; not needed going forward

## Project layout

```
Project/
├── main.py                     # FastAPI backend (API only — no HTML serving)
├── streamlit_app.py            # Streamlit frontend (new — item 14)
├── auth/
│   ├── auth_handler.py         # hashing, signup/login/admin-login (no more authenticate_user())
│   ├── auth_routes.py          # /auth/signup, /auth/login, /auth/admin-login — issues JWTs
│   └── jwt_handler.py          # NEW — JWT create/verify (item 12)
├── chat/
│   ├── chat_handler.py         # RAG pipeline: cache, CoT, history, live judge, dedup-aware
│   ├── chat_routes.py          # /chat, /upload — JWT-protected, session_id-based
│   └── guardrails.py           # emergency detection, disclaimers, non-medical notice
├── core/
│   ├── limiter.py              # shared slowapi rate limiter
│   ├── security.py             # NEW — get_current_user / require_admin JWT dependency
│   └── groq_client.py          # NEW — one shared cached Groq client (item 5)
├── database/
│   └── db_handler.py           # users + NEW conversations collection (item 6)
├── evaluation/
│   ├── live_judge.py           # the only judge now — wired into chat() (items 9, 10)
│   └── test_live_judge.py      # standalone sanity test, unchanged
├── vectordb/
│   ├── pinecone_handler.py     # direct Pinecone reads/writes, deterministic vector ids
│   └── vector_handler.py       # load/chunk/embed/search — normalization, separators, dedup
├── Load_Chunk_Embed_Pinecone_and_Launch_Server.ipynb   # NEW — the one requested notebook
├── requirements.txt
├── render.yaml                 # two free Render services
├── Procfile / Procfile.streamlit
└── .env.example
```

## Running entirely in Google Colab (no VS Code, no Render)

No application code changes are needed for this — `auth/`, `chat/`,
`vectordb/`, `database/`, `core/`, `evaluation/` are plain Python and don't
know or care what process launched them. Only the **launch step** differs:

1. Upload/clone this `Project/` folder into your Colab runtime.
2. Open `Load_Chunk_Embed_Pinecone_and_Launch_Server.ipynb` in Colab and run
   it top to bottom. Steps 1–8 install deps, configure env vars, and index
   your PDFs into Pinecone exactly as before.
3. **Step 9 ("Launch the server")** now runs both processes inside the same
   Colab VM:
   - FastAPI backend on `localhost:8000` — stays internal, never tunneled.
   - Streamlit frontend on `localhost:8501` — tunneled through **ngrok**,
     giving you one public `https://...ngrok-free.app` URL to open in your
     browser.
   - Only **one** ngrok tunnel is used (for Streamlit), since Streamlit talks
     to the backend over plain `localhost` inside the same VM — this keeps
     you within ngrok's free-tier single-tunnel-per-agent limit.
4. Set `NGROK_AUTHTOKEN` in the notebook's env cell (free at
   [ngrok's dashboard](https://dashboard.ngrok.com/get-started/your-authtoken))
   for longer-lived, less rate-limited tunnels — it works without one too.

One Colab/ngrok-specific detail: the Streamlit launch command in the
notebook passes `--server.enableCORS false --server.enableXsrfProtection
false`. Streamlit's default CSRF/CORS protection compares the browser's
`Origin` header against what it expects, which fails once the app is loaded
through ngrok's domain instead of `localhost` — these flags are needed
**only** for this Colab path. The Render deployment (`Procfile.streamlit`)
does **not** set them, since Render serves Streamlit directly on its own
domain and the mismatch doesn't occur.

## Local setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in MONGO_URI, GROQ_API_KEY, PINECONE_API_KEY, JWT_SECRET_KEY, etc.

# Terminal 1 — backend
uvicorn main:app --reload --port 8000

# Terminal 2 — frontend
export API_BASE_URL=http://localhost:8000
streamlit run streamlit_app.py
```

Then run through `Load_Chunk_Embed_Pinecone_and_Launch_Server.ipynb` once to
index your PDFs into Pinecone before chatting.

## Deploying to Render (free tier)

1. Push this repo to GitHub.
2. In Render, "New +" → "Blueprint" → point it at the repo (`render.yaml` is
   auto-detected) — this creates both `mediassist-api` and
   `mediassist-streamlit` as free web services.
3. Fill in the `sync: false` env vars in the Render dashboard (`MONGO_URI`,
   `GROQ_API_KEY`, `PINECONE_API_KEY`, `HF_TOKEN`, `JWT_SECRET_KEY`,
   `ADMIN_USERNAME`, `ADMIN_PASSWORD`).
4. Once `mediassist-api` has a live URL, update `mediassist-streamlit`'s
   `API_BASE_URL` env var to match it, then redeploy the Streamlit service.
5. Free-tier Render instances spin down when idle and cold-start on the next
   request — the first `/chat` after idle may take ~30–60s.

## CI/CD Pipeline

Every push runs an automated pipeline before anything reaches production —
see `.github/workflows/ci-cd.yml`.

```
push/PR → lint + unit tests → docker build check → (main only) deploy to Render
```

**1. Lint & Test** (`test` job) — runs on every push and pull request:
- `flake8` fails the build on real errors (syntax errors, undefined names);
  full style issues are reported but non-blocking.
- `pytest` runs the offline test suite (`evaluation/test_meta_conversation.py`,
  `evaluation/test_app_smoke.py`) — no Mongo/Pinecone/Groq credentials
  needed, since every external client in this codebase (`core/groq_client.py`,
  `database/db_handler.py`, `vectordb/pinecone_handler.py`) is instantiated
  lazily, not at import time.
- An import smoke test confirms `main.app` boots cleanly with no secrets set.

**2. Docker Build Check** (`docker-build` job) — builds the `Dockerfile`
image (not pushed anywhere) to catch container-level breakage — a missing
system dependency, a bad `COPY`, etc. — before it can reach a deploy.

**3. Deploy** (`deploy` job) — only on a direct push to `main`, and only if
both jobs above pass. Triggers Render's **Deploy Hooks** for both services
via `curl`, so a failing test or a build that won't containerize can never
ship, even though Render itself would otherwise deploy on every push.

### One-time setup to enable auto-deploy

1. In the Render dashboard, open **each** service (`mediassist-api` and
   `mediassist-streamlit`) → **Settings** → copy its **Deploy Hook** URL.
2. In GitHub: repo → **Settings → Secrets and variables → Actions** → add:
   - `RENDER_DEPLOY_HOOK_API` — the API service's deploy hook URL
   - `RENDER_DEPLOY_HOOK_STREAMLIT` — the Streamlit service's deploy hook URL
3. Still in Render, turn **Auto-Deploy OFF** for both services (Settings →
   Auto-Deploy). This hands deploy control entirely to the GitHub Actions
   gate above — otherwise Render would deploy on every push regardless of
   whether CI passed.
4. (Optional but recommended) Repo → **Settings → Branches** → add a branch
   protection rule for `main` requiring the `Lint & Test` and
   `Docker Build Check` status checks to pass before merging.

Until step 2 is done, the `deploy` job runs but no-ops with a warning — CI
still fully lints and tests every push either way.

### Manual LLM evaluation (`.github/workflows/llm-eval.yml`)

`evaluation/test_live_judge.py` makes real Groq API calls to sanity-check
the LLM-as-judge prompt itself (faithful vs. hallucinated vs. off-topic
answers), so it's intentionally **not** part of the automatic pipeline —
running it on every push would burn free-tier quota. Trigger it manually
from the **Actions** tab (`workflow_dispatch`) before a deploy that touches
`chat_handler.py` or `live_judge.py`; it needs a `GROQ_API_KEY` repo secret.

### Running the same checks locally

```bash
pip install -r requirements.txt -r requirements-dev.txt
flake8 . --select=E9,F63,F7,F82          # critical lint errors only
pytest -v                                 # same suite CI runs
docker build -t mediassist-api .          # same build CI runs
```

## Notes on the free-tier trade-offs (item 13)

- Typical `/chat` call: **2 Groq calls** (expansion+classification,
  generation) **+ 1** if `ENABLE_LIVE_JUDGE=true` (default) **+ 1 more**
  only when the judge fails an answer and it's regenerated once.
- Set `ENABLE_LIVE_JUDGE=false` to drop straight back to 2 calls/request.
- Conversation history is capped at `MAX_HISTORY_TURNS` (default 3) and each
  prior answer is truncated to 300 chars in the prompt, so a long-running
  conversation never blows up token usage.
- The expansion cache is bounded (`EXPANSION_CACHE_MAX_ENTRIES`,
  `EXPANSION_CACHE_TTL_SECONDS`) so repeat questions across users/sessions
  stay free after the first time they're asked.

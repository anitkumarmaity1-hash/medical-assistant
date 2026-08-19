# Dockerfile — FastAPI backend (mediassist-api)
#
# Render deploys this project from source with its own Python buildpack
# (see render.yaml), so this file isn't required for the current Render
# deployment. It exists so the project can also run anywhere else that
# speaks Docker (a recruiter's laptop, another cloud, a local demo) with
# one command, and so CI can verify the image actually builds — see
# .github/workflows/ci-cd.yml → docker-build job.

FROM python:3.12-slim AS base

# Prevent .pyc files and force stdout/stderr to be unbuffered (so
# `docker logs` shows prints in real time instead of on a delay).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps: pymupdf and a couple of transitive packages need a C
# toolchain to build wheels on some platforms.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first, separately from the app code, so Docker's
# layer cache skips this (slow) step on every code-only change.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Now bring in the actual application code.
COPY . .

# Cloud platforms (Render, Railway, Fly.io, Cloud Run) inject $PORT at
# runtime; 8000 here is just a sane local default.
ENV PORT=8000
EXPOSE 8000

# Basic container-level liveness check — fails the container if the
# API stops responding, so an orchestrator (Docker/Kubernetes/Render)
# knows to restart it.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",8000)}/')" || exit 1

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT}"]

# evaluation/test_app_smoke.py
# CI smoke test: confirms the FastAPI app boots and its unauthenticated
# routes respond, without touching Mongo/Pinecone/Groq/HuggingFace.
# Deliberately does NOT call /health — that endpoint reaches out to
# every real external dependency and would either hang or fail in CI,
# where none of them are reachable.

from fastapi.testclient import TestClient
import main

client = TestClient(main.app)


def test_root_endpoint_ok():
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["service"] == "RBAC Medical Chatbot API"
    assert body["status"] == "ok"


def test_docs_available():
    # /docs is FastAPI's auto-generated Swagger UI — should always be
    # reachable, confirming the app's route table built correctly.
    resp = client.get("/docs")
    assert resp.status_code == 200


def test_protected_chat_route_requires_auth():
    # No Authorization header → should be rejected, not 500.
    resp = client.post("/chat", json={"question": "test"})
    assert resp.status_code in (401, 403)

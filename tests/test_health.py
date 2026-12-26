"""
tests/test_health.py
----------------------
Basic smoke tests for the health endpoint and app bootstrap. These
tests do not require a real OpenAI API key since they only exercise
endpoints that don't call the LLM.

Run with:
    pytest -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    # Entering the client runs the app's lifespan, which creates the tables.
    with TestClient(app) as test_client:
        yield test_client


def test_health_check(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "app_name" in data
    assert "openai_configured" in data


def test_index_page_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_upload_page_loads(client):
    response = client.get("/upload")
    assert response.status_code == 200


def test_chat_page_loads(client):
    response = client.get("/chat")
    assert response.status_code == 200


def test_list_documents_empty_ok(client):
    response = client.get("/api/documents")
    assert response.status_code == 200
    data = response.json()
    assert "documents" in data
    assert isinstance(data["total"], int)


def test_upload_rejects_non_pdf(client):
    response = client.post(
        "/api/upload",
        files={"files": ("test.txt", b"hello world", "text/plain")},
    )
    assert response.status_code == 400


def test_get_nonexistent_document_404(client):
    response = client.get("/api/documents/does-not-exist")
    assert response.status_code == 404


def test_swagger_docs_available(client):
    response = client.get("/docs")
    assert response.status_code == 200


def test_openapi_schema_available(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"]


def test_create_conversation_sets_timestamps(client):
    created = client.post("/api/conversations", json={})
    assert created.status_code == 201
    body = created.json()
    assert body["created_at"] and body["updated_at"]

    listed = client.get("/api/conversations")
    assert listed.status_code == 200
    assert body["id"] in [c["id"] for c in listed.json()["conversations"]]

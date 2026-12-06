from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from src.config import Settings
from src.main import create_app


@pytest.fixture()
def client(settings: Settings) -> Iterator[TestClient]:
    app = create_app(settings)
    with TestClient(app) as test_client:
        response = test_client.post("/ingest", json={"reset": True})
        assert response.status_code == 200
        yield test_client


def test_health_reports_ready_store(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["ready"] is True
    assert body["chunks"] > 0
    assert body["documents"] == 2
    assert body["llm_provider"] == "offline"


def test_query_returns_answer_citations_and_sources(client: TestClient) -> None:
    response = client.post(
        "/query",
        json={"question": "How many PTO days do employees get?", "top_k": 3},
    )

    assert response.status_code == 200
    body = response.json()
    assert "20 days" in body["answer"]
    assert body["citations"]
    assert body["sources"]
    assert body["sources"][0]["cited"] is True
    assert body["sources"][0]["text"]
    assert body["mode"] == "offline-extractive"


def test_query_validation(client: TestClient) -> None:
    response = client.post("/query", json={"question": "   ", "top_k": 3})
    assert response.status_code == 422
    short_padded = client.post("/query", json={"question": "  a  ", "top_k": 3})
    assert short_padded.status_code == 422


def test_sources_endpoint(client: TestClient) -> None:
    response = client.get("/sources")

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert {item["source"] for item in body["sources"]} == {"handbook.md", "security.md"}


def test_retrieve_chunks_and_techniques_endpoints(client: TestClient) -> None:
    retrieve_res = client.post(
        "/retrieve",
        json={"question": "How many PTO days?", "top_k": 2, "retrieval_mode": "simple"},
    )
    assert retrieve_res.status_code == 200
    retrieve_body = retrieve_res.json()
    assert retrieve_body["retrieval_mode"] == "simple"
    assert len(retrieve_body["sources"]) == 2
    assert "Context 1" in retrieve_body["formatted_context"]

    chunks_res = client.get("/chunks?source=handbook.md&limit=10")
    assert chunks_res.status_code == 200
    chunks_body = chunks_res.json()
    assert chunks_body["count"] >= 1
    assert all(chunk["source"] == "handbook.md" for chunk in chunks_body["chunks"])
    assert chunks_body["vector_backend"] == "sqlite"

    tech_res = client.get("/techniques")
    assert tech_res.status_code == 200
    assert {t["id"] for t in tech_res.json()["techniques"]} == {
        "simple",
        "hybrid",
        "convo_rag",
        "rag_stream",
    }


def test_document_upload_and_delete_roundtrip(client: TestClient) -> None:
    upload_res = client.post(
        "/documents/upload",
        files={"file": ("onboarding.md", b"# Onboarding\n\nNew hires receive a YubiKey on day one.", "text/markdown")},
    )
    assert upload_res.status_code == 200
    upload_body = upload_res.json()
    assert upload_body["source"] == "onboarding.md"
    assert upload_body["chunks"] >= 1

    query_res = client.post(
        "/query",
        json={"question": "What do new hires receive on day one?", "retrieval_mode": "hybrid"},
    )
    assert query_res.status_code == 200
    assert "YubiKey" in query_res.json()["answer"]

    bad_ext = client.post(
        "/documents/upload",
        files={"file": ("malware.exe", b"nope", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    delete_res = client.delete("/documents/onboarding.md")
    assert delete_res.status_code == 200
    assert delete_res.json()["deleted"] == "onboarding.md"
    assert delete_res.json()["chunks_removed"] >= 1


def test_query_before_ingest_returns_conflict(settings: Settings) -> None:
    app = create_app(settings)
    with TestClient(app) as empty_client:
        response = empty_client.post("/query", json={"question": "How much PTO?"})

    assert response.status_code == 409
    assert "ingest" in response.json()["hint"].lower()

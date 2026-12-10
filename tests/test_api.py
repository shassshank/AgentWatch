"""API endpoints + cross-process export, via FastAPI's TestClient. No API key needed."""
from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

import src.tracing.exporter as exporter
from src.api.main import app
from src.tracing.tracer import agent_span, clear_spans, setup_tracer


@pytest.fixture
def client():
    clear_spans()
    setup_tracer("test-api")
    yield TestClient(app)
    clear_spans()


def test_health(client):
    assert client.get("/health").json()["status"] == "healthy"


def test_ingest_and_read_run(client):
    payload = {"run_id": "run-a", "total_tokens": 42, "nodes": [{"agent_name": "X"}]}
    assert client.post("/runs", json=payload).status_code == 201
    assert client.get("/runs").json()[0]["run_id"] == "run-a"
    assert client.get("/runs/run-a").json()["total_tokens"] == 42
    assert client.delete("/runs/run-a").json() == {"deleted": "run-a"}
    assert client.get("/runs/run-a").status_code == 404


def test_rejects_unsafe_run_ids(client):
    assert client.post("/runs", json={"run_id": "../../evil"}).status_code == 400
    assert client.post("/evals", json={"run_id": ".hidden"}).status_code == 400
    assert client.get("/runs/..%2Fsecret").status_code in (400, 404)


def test_ingest_and_read_eval(client):
    payload = {"run_id": "eval-a", "label": "demo", "timestamp": "2026-12-10T00:00:00+00:00",
               "avg_overall": 7.5, "samples": [{"question": "q"}]}
    assert client.post("/evals", json=payload).status_code == 201
    [summary] = client.get("/evals").json()
    assert summary["label"] == "demo" and "samples" not in summary
    assert client.get("/evals/eval-a").json()["samples"] == [{"question": "q"}]
    assert client.get("/evals/missing").status_code == 404


def test_export_runs_posts_spans_from_agent_process(client, monkeypatch):
    """The agent's own spans reach the API through POST /runs (the gap /runs/flush could not cover)."""
    def via_test_client(path, payload, base=None, timeout=10.0):
        return client.post(path, json=payload).status_code == 201

    monkeypatch.setattr(exporter, "post_json", via_test_client)
    run_id = str(uuid.uuid4())
    with agent_span("gen", agent_name="Gen", run_id=run_id,
                    attributes={"llm.input_tokens": 100, "llm.output_tokens": 50}):
        pass

    result = exporter.export_runs()
    assert result == {"sent": [run_id], "saved_locally": []}
    stored = client.get(f"/runs/{run_id}").json()
    assert stored["total_tokens"] == 150 and stored["nodes"][0]["agent_name"] == "Gen"


def test_export_runs_falls_back_to_data_dir_when_api_down(client, isolated_data_dir):
    run_id = str(uuid.uuid4())
    with agent_span("gen", agent_name="Gen", run_id=run_id):
        pass

    result = exporter.export_runs(api_base="http://127.0.0.1:9")  # nothing listens on port 9
    assert result == {"sent": [], "saved_locally": [run_id]}
    assert (isolated_data_dir / "runs" / f"{run_id}.json").exists()
    assert client.get(f"/runs/{run_id}").status_code == 200  # the API reads the same folder


def test_cors_allows_dashboard_origin_only(client):
    ok = client.options("/runs", headers={"Origin": "http://localhost:8501", "Access-Control-Request-Method": "GET"})
    bad = client.options("/runs", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:8501"
    assert "access-control-allow-origin" not in bad.headers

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
    assert result["sent"] == [run_id] and not result["saved_locally"]
    stored = client.get(f"/runs/{run_id}").json()
    assert stored["total_tokens"] == 150 and stored["nodes"][0]["agent_name"] == "Gen"


def test_export_runs_falls_back_to_data_dir_when_api_down(client, isolated_data_dir):
    run_id = str(uuid.uuid4())
    with agent_span("gen", agent_name="Gen", run_id=run_id):
        pass

    result = exporter.export_runs(api_base="http://127.0.0.1:9")  # nothing listens on port 9
    assert result["saved_locally"] == [run_id] and not result["sent"]
    assert (isolated_data_dir / "runs" / f"{run_id}.json").exists()
    assert client.get(f"/runs/{run_id}").status_code == 200  # the API reads the same folder


def test_cors_allows_dashboard_origin_only(client):
    ok = client.options("/runs", headers={"Origin": "http://localhost:8501", "Access-Control-Request-Method": "GET"})
    bad = client.options("/runs", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:8501"
    assert "access-control-allow-origin" not in bad.headers


def test_api_key_guards_everything_but_health(client, monkeypatch):
    monkeypatch.setenv("AW_API_KEY", "s3cret")
    assert client.get("/health").status_code == 200
    for method, path in [("GET", "/runs"), ("GET", "/stats"), ("GET", "/evals"), ("POST", "/runs"),
                         ("DELETE", "/runs/x"), ("POST", "/eval/score"), ("POST", "/runs/flush"),
                         ("GET", "/evals/compare?baseline=a&candidate=b"), ("GET", "/runs/x/diagnosis")]:
        assert client.request(method, path).status_code == 401, path
    assert client.get("/runs", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/runs", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_bad_run_payloads_do_not_poison_the_manifest(client):
    assert client.post("/runs", json={"run_id": "a", "timestamp": 5}).status_code == 422
    assert client.post("/runs", json={"run_id": "a", "total_tokens": -1}).status_code == 422
    assert client.get("/runs?limit=-1").status_code == 422
    assert client.post("/runs", json={"run_id": "a", "timestamp": None}).status_code == 201
    assert client.get("/runs").json()[0]["timestamp"]


def test_stats(client):
    assert client.get("/stats").json()["run_count"] == 0
    for i, status in enumerate(["ok", "ok", "ok", "error"], start=1):
        client.post("/runs", json={"run_id": f"r{i}", "timestamp": f"2026-12-0{i}T00:00:00+00:00", "status": status,
                                   "total_tokens": 10 * i, "total_cost_usd": 0.01, "total_duration_ms": 100.0 * i,
                                   "model": "m1" if i < 3 else "m2"})
    stats = client.get("/stats").json()
    assert (stats["run_count"], stats["error_rate"], stats["total_tokens"]) == (4, 0.25, 100)
    assert (stats["p50_duration_ms"], stats["p95_duration_ms"]) == (200.0, 400.0)
    assert {m["model"]: m["tokens"] for m in stats["by_model"]} == {"m1": 30, "m2": 70}
    assert [d["date"] for d in stats["by_day"]] == ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]


def test_diagnosis_flags_failed_node(client):
    client.post("/runs", json={"run_id": "bad", "status": "error",
                               "nodes": [{"agent_name": "Gen", "error": "boom", "duration_ms": 5}]})
    diagnosis = client.get("/runs/bad/diagnosis").json()
    assert diagnosis["health"] == "critical" and diagnosis["findings"][0]["node"] == "Gen"
    assert client.get("/runs/missing/diagnosis").status_code == 404


def test_compare_and_delete_evals(client):
    for run_id, overall in [("base", 9.0), ("cand", 5.0)]:
        client.post("/evals", json={"run_id": run_id, "label": run_id, "avg_overall": overall, "scored_count": 1,
                                    "samples": [{"question": "q", "scores": {"overall": overall, "error": None}}]})
    result = client.get("/evals/compare", params={"baseline": "base", "candidate": "cand"}).json()
    assert result["passed"] is False and result["regressed_samples"][0]["question"] == "q"
    assert client.get("/evals/compare", params={"baseline": "base", "candidate": "nope"}).status_code == 404
    assert client.delete("/evals/cand").json() == {"deleted": "cand"}
    assert client.delete("/evals/cand").status_code == 404

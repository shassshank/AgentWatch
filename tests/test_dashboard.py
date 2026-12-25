"""Runs the Streamlit app against the real API app (in process, no network)."""
from __future__ import annotations

from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient

import src.api.main as main
from src.eval.judge import JudgeResult

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
DASHBOARD = str(Path(__file__).parent.parent / "app" / "dashboard.py")


@pytest.fixture
def api(monkeypatch):
    import streamlit as st

    client = TestClient(main.app)

    def fake_request(method, url, timeout=None, **kwargs):
        r = client.request(method, url.replace("http://localhost:8000", ""), **kwargs)
        resp = requests.Response()
        resp.status_code, resp._content, resp.url = r.status_code, r.content, url
        return resp

    monkeypatch.delenv("AW_API_BASE", raising=False)
    monkeypatch.setattr(requests, "request", fake_request)
    st.cache_data.clear()
    yield client
    st.cache_data.clear()


def _render():
    app = AppTest.from_file(DASHBOARD, default_timeout=30).run()
    assert not app.exception, app.exception
    return app


def test_empty_state(api):
    assert any("No runs yet" in i.value for i in _render().info)


def test_run_detail_renders_when_error_is_null(api):
    """Every healthy run carries `error: null`; the detail panel used to treat that as a failure."""
    api.post("/runs", json={"run_id": "r1", "error": None, "total_tokens": 42, "total_duration_ms": 10.0,
                            "nodes": [{"agent_name": "<b>Gen</b>", "duration_ms": 10.0, "error": None}]})
    app = _render()
    assert not app.error
    assert {m.label: m.value for m in app.metric}["Duration (ms)"] == "10.0"
    assert any("Health:" in m.value for m in app.markdown)


def test_compare_defaults_to_older_run_as_baseline(api):
    for run_id, day, overall in [("old", 1, 9.0), ("new", 2, 4.0)]:
        api.post("/evals", json={"run_id": run_id, "label": run_id, "timestamp": f"2026-12-0{day}T00:00:00+00:00",
                                 "avg_overall": overall, "scored_count": 1, "samples": []})
    app = _render()
    assert app.selectbox(key="eval_baseline").value == "old"
    assert app.selectbox(key="eval_candidate").value == "new"
    assert any("FAIL" in e.value for e in app.error)


def test_single_scorer_shows_result_without_any_evals(api, monkeypatch):
    monkeypatch.setattr(main, "judge_score", lambda q, c, a: JudgeResult(overall=8.0))
    app = _render()
    for area, text in zip(app.text_area, ["q", "c", "a"]):
        area.input(text)
    next(b for b in app.button if "Score with" in b.label).click()
    app.run()
    assert not app.exception and not app.error
    assert {m.label: m.value for m in app.metric}["Overall"] == "8.0"

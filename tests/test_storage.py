"""Run store + config: data dirs, manifest, run_id validation. No API key needed."""
from __future__ import annotations

import pytest

from src.config import data_root, evals_dir, is_valid_run_id, runs_dir
from src.storage.run_store import delete_run, list_runs, load_run, save_run_dict
from src.tracing.span_processor import _calc_cost


def _run(run_id: str, tokens: int = 10) -> dict:
    return {"run_id": run_id, "total_tokens": tokens, "total_cost_usd": 0.001,
            "total_duration_ms": 12.5, "status": "ok", "model": "gemini-2.5-flash",
            "nodes": [{"agent_name": "A"}, {"agent_name": "B"}]}


def test_dirs_follow_aw_data_dir(isolated_data_dir):
    assert data_root() == isolated_data_dir
    assert runs_dir() == isolated_data_dir / "runs"
    assert evals_dir() == isolated_data_dir / "evals"


def test_save_load_list_delete_roundtrip(isolated_data_dir):
    save_run_dict(_run("run-1"))
    assert (isolated_data_dir / "runs" / "run-1.json").exists()
    assert load_run("run-1")["total_tokens"] == 10
    [entry] = list_runs()
    assert entry["run_id"] == "run-1" and entry["node_count"] == 2
    assert delete_run("run-1") is True
    assert load_run("run-1") is None and list_runs() == []


def test_resaving_replaces_manifest_entry():
    save_run_dict(_run("run-1", tokens=10))
    save_run_dict(_run("run-1", tokens=99))
    [entry] = list_runs()
    assert entry["total_tokens"] == 99


@pytest.mark.parametrize("bad", ["../etc/passwd", "a/b", ".hidden", "", "_manifest", "x" * 200])
def test_invalid_run_ids_rejected(bad):
    assert not is_valid_run_id(bad)
    with pytest.raises(ValueError):
        save_run_dict(_run(bad))
    assert load_run(bad) is None
    assert delete_run(bad) is False


def test_uuid_run_ids_accepted():
    assert is_valid_run_id("3f2c9a1e-7b4d-4c2a-9e1f-0a1b2c3d4e5f")


def test_pricing_override_via_env(monkeypatch):
    monkeypatch.setenv("AW_PRICING_JSON", '{"my-model": {"input": 1.0, "output": 2.0}}')
    assert _calc_cost("my-model", 1000, 1000) == pytest.approx(3.0)

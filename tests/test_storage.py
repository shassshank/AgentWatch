"""Run store + config: data dirs, manifest, run_id validation. No API key needed."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from src.client import post_json
from src.config import data_root, evals_dir, is_valid_run_id, runs_dir
from src.storage.atomic import atomic_write_text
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


def test_concurrent_saves_lose_nothing():
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda i: save_run_dict(_run(f"run-{i}")), range(60)))
    assert len(list_runs()) == 60


@pytest.mark.skipif(sys.platform == "win32", reason="needs fcntl")
def test_saves_from_other_processes_lose_nothing(isolated_data_dir):
    code = ("import sys; from src.storage.run_store import save_run_dict\n"
            "for i in range(15): save_run_dict({'run_id': f'{sys.argv[1]}-{i}'})")
    env = {**os.environ, "AW_DATA_DIR": str(isolated_data_dir)}
    root = Path(__file__).resolve().parent.parent
    procs = [subprocess.Popen([sys.executable, "-c", code, p], env=env, cwd=root) for p in "abc"]
    assert [p.wait(60) for p in procs] == [0, 0, 0]
    assert len(list_runs()) == 45


@pytest.mark.parametrize("damage", [None, "{not json", '{"a": 1}'])
def test_manifest_rebuilt(isolated_data_dir, damage):
    save_run_dict(_run("run-1"))
    save_run_dict(_run("run-2"))
    manifest = isolated_data_dir / "runs" / "_manifest.json"
    manifest.unlink() if damage is None else manifest.write_text(damage)
    assert {m["run_id"] for m in list_runs()} == {"run-1", "run-2"}


def test_corrupt_run_and_negative_limit(isolated_data_dir):
    save_run_dict(_run("run-1"))
    (isolated_data_dir / "runs" / "run-1.json").write_text("{oops")
    assert load_run("run-1") is None
    assert list_runs(-1) == []


def test_atomic_write_keeps_old_content_on_failure(tmp_path):
    target = tmp_path / "sub" / "f.txt"
    atomic_write_text(target, "héllo")
    with pytest.raises(UnicodeEncodeError):
        atomic_write_text(target, "\ud800")
    assert target.read_text(encoding="utf-8") == "héllo"
    assert [p.name for p in target.parent.iterdir()] == ["f.txt"]


def test_post_json_api_key_and_odd_values(monkeypatch):
    seen = []

    def fake_urlopen(req, timeout):
        seen.append(req)
        raise OSError("offline")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.delenv("AW_API_KEY", raising=False)
    assert post_json("/runs", {"p": Path("x")}) is False
    monkeypatch.setenv("AW_API_KEY", "k")
    post_json("/runs", {})
    assert json.loads(seen[0].data) == {"p": "x"}
    assert [r.get_header("X-api-key") for r in seen] == [None, "k"]

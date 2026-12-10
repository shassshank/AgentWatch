"""
Persistent run store — writes run dicts to JSON files under <AW_DATA_DIR>/runs/.

Each run gets its own file: <runs_dir>/<run_id>.json
A manifest file (<runs_dir>/_manifest.json) keeps a quick summary index
so the dashboard can list runs without loading every file.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import is_valid_run_id, runs_dir
from src.tracing.span_processor import RunRecord

MANIFEST_LIMIT = 500


def _dir() -> Path:
    d = runs_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _check_id(run_id: str) -> None:
    if not is_valid_run_id(run_id):
        raise ValueError(f"Invalid run_id {run_id!r}")


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def save_run_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Persist a run dict (RunRecord.to_dict() shape). Returns the stored payload."""
    run_id = str(payload.get("run_id", ""))
    _check_id(run_id)
    payload = dict(payload)
    payload.setdefault("timestamp", datetime.now(timezone.utc).isoformat())

    d = _dir()
    (d / f"{run_id}.json").write_text(json.dumps(payload, indent=2))

    manifest_path = d / "_manifest.json"
    manifest = [m for m in _read_manifest(manifest_path) if m.get("run_id") != run_id]
    manifest.append({
        "run_id": run_id,
        "timestamp": payload["timestamp"],
        "total_tokens": payload.get("total_tokens", 0),
        "total_cost_usd": round(float(payload.get("total_cost_usd", 0.0)), 6),
        "total_duration_ms": round(float(payload.get("total_duration_ms", 0.0)), 2),
        "status": payload.get("status", "ok"),
        "model": payload.get("model", ""),
        "node_count": len(payload.get("nodes", [])),
    })
    manifest = sorted(manifest, key=lambda m: m["timestamp"], reverse=True)[:MANIFEST_LIMIT]
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return payload


def save_run(record: RunRecord) -> dict[str, Any]:
    return save_run_dict(record.to_dict())


def load_run(run_id: str) -> dict[str, Any] | None:
    if not is_valid_run_id(run_id):
        return None
    run_file = _dir() / f"{run_id}.json"
    if not run_file.exists():
        return None
    return json.loads(run_file.read_text())


def list_runs(limit: int = 100) -> list[dict[str, Any]]:
    return _read_manifest(_dir() / "_manifest.json")[:limit]


def delete_run(run_id: str) -> bool:
    if not is_valid_run_id(run_id):
        return False
    d = _dir()
    run_file = d / f"{run_id}.json"
    if not run_file.exists():
        return False
    run_file.unlink()
    manifest_path = d / "_manifest.json"
    if manifest_path.exists():
        manifest = [m for m in _read_manifest(manifest_path) if m.get("run_id") != run_id]
        manifest_path.write_text(json.dumps(manifest, indent=2))
    return True

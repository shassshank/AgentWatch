"""
Persistent run store — writes run dicts to JSON files under <AW_DATA_DIR>/runs/.

Each run gets its own file: <runs_dir>/<run_id>.json
A manifest file (<runs_dir>/_manifest.json) keeps a quick summary index
so the dashboard can list runs without loading every file.
"""
from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.config import is_valid_run_id, runs_dir
from src.storage.atomic import atomic_write_text
from src.tracing.span_processor import RunRecord

try:
    import fcntl
except ImportError:  # Windows: thread lock only
    fcntl = None  # type: ignore[assignment]

MANIFEST_LIMIT = 500
MANIFEST_NAME = "_manifest.json"
_LOCK = threading.RLock()


def _dir() -> Path:
    d = runs_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _check_id(run_id: str) -> None:
    if not is_valid_run_id(run_id):
        raise ValueError(f"Invalid run_id {run_id!r}")


@contextmanager
def _locked(d: Path) -> Iterator[None]:
    """Serialise manifest updates across threads and, where fcntl exists, across processes."""
    with _LOCK:
        if fcntl is None:
            yield
            return
        with open(d / "_manifest.lock", "a", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)


def _read_json(path: Path) -> Any:
    """Parsed JSON, or None if the file is missing or corrupt."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _num(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _summary(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": payload["run_id"],
        "timestamp": payload["timestamp"],
        "total_tokens": payload.get("total_tokens", 0),
        "total_cost_usd": round(_num(payload.get("total_cost_usd")), 6),
        "total_duration_ms": round(_num(payload.get("total_duration_ms")), 2),
        "status": payload.get("status", "ok"),
        "model": payload.get("model", ""),
        "node_count": len(payload.get("nodes") or []),
    }


def _newest_first(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(entries, key=lambda m: str(m.get("timestamp") or ""), reverse=True)[:MANIFEST_LIMIT]


def _rebuild_manifest(d: Path) -> list[dict[str, Any]]:
    entries = []
    for path in d.glob("*.json"):
        if not is_valid_run_id(path.stem):
            continue
        payload = _read_json(path)
        if not isinstance(payload, dict):
            continue
        payload["run_id"] = path.stem
        if not payload.get("timestamp"):
            payload["timestamp"] = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
        entries.append(_summary(payload))
    return _newest_first(entries)


def _read_manifest(d: Path) -> list[dict[str, Any]] | None:
    """Manifest entries, or None if the file is missing or corrupt."""
    data = _read_json(d / MANIFEST_NAME)
    if not isinstance(data, list) or not all(isinstance(m, dict) for m in data):
        return None
    return data


def _write_manifest(d: Path, entries: list[dict[str, Any]]) -> None:
    atomic_write_text(d / MANIFEST_NAME, json.dumps(entries, indent=2, default=str))


def _load_manifest(d: Path) -> list[dict[str, Any]]:
    """Manifest entries, rebuilt from the run files when needed. Call with the lock held."""
    manifest = _read_manifest(d)
    return _rebuild_manifest(d) if manifest is None else manifest


def save_run_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Persist a run dict (RunRecord.to_dict() shape). Returns the stored payload."""
    run_id = str(payload.get("run_id", ""))
    _check_id(run_id)
    payload = dict(payload)
    payload["run_id"] = run_id
    if not payload.get("timestamp"):
        payload["timestamp"] = datetime.now(timezone.utc).isoformat()
    entry = _summary(payload)
    text = json.dumps(payload, indent=2, default=str)

    d = _dir()
    with _locked(d):
        atomic_write_text(d / f"{run_id}.json", text)
        manifest = [m for m in _load_manifest(d) if m.get("run_id") != run_id]
        _write_manifest(d, _newest_first(manifest + [entry]))
    return payload


def save_run(record: RunRecord) -> dict[str, Any]:
    return save_run_dict(record.to_dict())


def load_run(run_id: str) -> dict[str, Any] | None:
    """The stored run, or None if it is missing or its file is corrupt."""
    if not is_valid_run_id(run_id):
        return None
    data = _read_json(_dir() / f"{run_id}.json")
    return data if isinstance(data, dict) else None


def list_runs(limit: int = 100) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    d = _dir()
    manifest = _read_manifest(d)
    if manifest is None:
        with _locked(d):
            manifest = _load_manifest(d)
            if manifest:
                _write_manifest(d, manifest)
    return manifest[:limit]


def delete_run(run_id: str) -> bool:
    if not is_valid_run_id(run_id):
        return False
    d = _dir()
    with _locked(d):
        try:
            (d / f"{run_id}.json").unlink()
        except FileNotFoundError:
            return False
        _write_manifest(d, [m for m in _load_manifest(d) if m.get("run_id") != run_id])
    return True

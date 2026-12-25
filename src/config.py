"""
Shared runtime configuration for AgentWatch.

Every setting is read from the environment at call time (not import time),
so tests and long-running processes pick up changes without a reload.

  AW_DATA_DIR      root data folder; runs live in <root>/runs, evals in <root>/evals
  AW_MODEL         default Gemini model for agents and cost estimates
  AW_API_BASE      where clients send runs and evals
  AW_API_KEY       optional key that clients send as X-API-Key
  AW_CORS_ORIGINS  comma-separated browser origins allowed to call the API
"""
from __future__ import annotations

import os
import re
from pathlib import Path

DEFAULT_MODEL_FALLBACK = "gemini-2.5-flash"

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def data_root() -> Path:
    return Path(os.environ.get("AW_DATA_DIR") or "data")


def runs_dir() -> Path:
    return data_root() / "runs"


def evals_dir() -> Path:
    return data_root() / "evals"


def default_model() -> str:
    return os.environ.get("AW_MODEL") or DEFAULT_MODEL_FALLBACK


def api_base() -> str:
    return (os.environ.get("AW_API_BASE") or "http://localhost:8000").rstrip("/")


def api_key() -> str | None:
    return (os.environ.get("AW_API_KEY") or "").strip() or None


def cors_origins() -> list[str]:
    raw = os.environ.get("AW_CORS_ORIGINS") or "http://localhost:8501"
    return [o.strip() for o in raw.split(",") if o.strip()]


def is_valid_run_id(run_id: str) -> bool:
    """Run IDs become file names, so allow only safe characters (no slashes, no leading dot)."""
    return bool(_RUN_ID_RE.match(run_id or "")) and run_id != "_manifest"

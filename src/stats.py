"""Aggregate statistics over run summaries (the manifest rows returned by list_runs)."""
from __future__ import annotations

import math
from typing import Any


def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile; 0.0 for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)]


def _group(runs: list[dict[str, Any]], key_name: str, key_fn) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for run in runs:
        key = key_fn(run)
        g = groups.setdefault(key, {key_name: key, "runs": 0, "tokens": 0, "cost_usd": 0.0})
        g["runs"] += 1
        g["tokens"] += run.get("total_tokens") or 0
        g["cost_usd"] += run.get("total_cost_usd") or 0.0
    for g in groups.values():
        g["cost_usd"] = round(g["cost_usd"], 6)
    return list(groups.values())


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    durations = [float(r.get("total_duration_ms") or 0.0) for r in runs]
    errors = sum(1 for r in runs if r.get("status") == "error")
    by_model = _group(runs, "model", lambda r: r.get("model") or "unknown")
    by_day = _group(runs, "date", lambda r: str(r.get("timestamp") or "")[:10] or "unknown")
    return {
        "run_count": len(runs),
        "error_count": errors,
        "error_rate": round(errors / len(runs), 4) if runs else 0.0,
        "total_tokens": sum(r.get("total_tokens") or 0 for r in runs),
        "total_cost_usd": round(sum(r.get("total_cost_usd") or 0.0 for r in runs), 6),
        "p50_duration_ms": _percentile(durations, 50),
        "p95_duration_ms": _percentile(durations, 95),
        "by_model": sorted(by_model, key=lambda g: g["cost_usd"], reverse=True),
        "by_day": sorted(by_day, key=lambda g: g["date"]),
    }

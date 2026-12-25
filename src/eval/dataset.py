"""Load eval test sets from JSONL (one object per line) or JSON (a list, or {"samples": [...]})."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _check(item: Any, where: str, seen: dict[str, str]) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"{where}: expected an object, got {type(item).__name__}")
    question = item.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"{where}: 'question' must be a non-empty string")
    for key in ("expected", "context"):
        if key in item and not isinstance(item[key], str):
            raise ValueError(f"{where}: {key!r} must be a string")
    if question in seen:
        raise ValueError(f"{where}: duplicate question (first at {seen[question]})")
    seen[question] = where
    return item


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    """Return validated samples; extra keys are kept. Raises ValueError naming the file and line/item."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    seen: dict[str, str] = {}
    samples = []
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: line {exc.lineno}: invalid JSON: {exc.msg}") from exc
        if isinstance(data, dict):
            data = data.get("samples")
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected a list or an object with a 'samples' list")
        samples = [_check(item, f"{path}: item {n}", seen) for n, item in enumerate(data, 1)]
    else:
        for n, line in enumerate(text.split("\n"), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}: line {n}: invalid JSON: {exc.msg}") from exc
            samples.append(_check(item, f"{path}: line {n}", seen))
    if not samples:
        raise ValueError(f"{path}: dataset is empty")
    return samples

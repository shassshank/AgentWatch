"""Minimal JSON client for the AgentWatch API (stdlib only, so agents need no extra deps)."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from src.config import api_base, api_key


def post_json(path: str, payload: dict[str, Any], base: str | None = None, timeout: float = 10.0) -> bool:
    """POST payload to <base><path>. Returns True on a 2xx response, False if the API is unreachable."""
    url = f"{(base or api_base()).rstrip('/')}{path}"
    headers = {"Content-Type": "application/json"}
    key = api_key()
    if key:
        headers["X-API-Key"] = key
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, default=str).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, OSError):
        return False

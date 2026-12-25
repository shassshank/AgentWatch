"""
Converts raw OTel spans → structured AgentWatch run records.

Each LangGraph run is identified by a `run.id` attribute on every span.
This processor groups spans by run_id and builds a RunRecord with:
  - per-node timing
  - token usage (input + output + total)
  - tool calls extracted from span events
  - agent state transitions
  - latency per DAG node
  - cost-per-request (calculated from token counts + model pricing)

Token counts are summed over all spans of a run. Record each LLM call on one
span only: if a parent span repeats the tokens of its children, they are
counted (and priced) twice.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan

from src.config import default_model

# Paid-tier list prices, USD per 1k tokens. Prices change often: check
# https://ai.google.dev/gemini-api/docs/pricing and override any entry with
# AW_PRICING_JSON='{"model": {"input": 0.0003, "output": 0.0025}}'.
PRICING_PER_1K = {
    "gemini-2.5-flash":      {"input": 0.0003,  "output": 0.0025},
    "gemini-2.5-flash-lite": {"input": 0.0001,  "output": 0.0004},
    "gemini-2.5-pro":        {"input": 0.00125, "output": 0.01},
    "gpt-4o":                {"input": 0.0025,  "output": 0.01},
    "gpt-4o-mini":           {"input": 0.00015, "output": 0.0006},
    # fallback
    "default":               {"input": 0.001,   "output": 0.002},
}

# Run id given to spans that carry no run.id attribute
ORPHAN_RUN_ID = "orphan"


def _is_price(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0)


def _pricing() -> dict[str, dict[str, float]]:
    table = dict(PRICING_PER_1K)
    raw = os.environ.get("AW_PRICING_JSON")
    if raw:
        try:
            overrides = json.loads(raw)
        except ValueError:
            overrides = None
        if isinstance(overrides, dict):
            for name, entry in overrides.items():
                if not isinstance(entry, dict):
                    continue
                # A partial entry may adjust a known model; otherwise both prices are needed.
                merged = {**table.get(name, {}), **entry}
                if _is_price(merged.get("input")) and _is_price(merged.get("output")):
                    table[name] = merged
    return table


def _price_for(model: str) -> dict[str, float]:
    """Exact name first, then without a "models/" style path, then the longest "<name>-" prefix."""
    table = _pricing()
    if model in table:
        return table[model]
    short = model.rsplit("/", 1)[-1]
    if short in table:
        return table[short]
    prefixes = [name for name in table if name != "default" and short.startswith(f"{name}-")]
    return table[max(prefixes, key=len)] if prefixes else table["default"]


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return str(value)


def _utc_iso(ns: int | None = None) -> str:
    when = datetime.now(timezone.utc) if ns is None else datetime.fromtimestamp(ns / 1e9, timezone.utc)
    return when.isoformat()


@dataclass
class NodeRecord:
    agent_name: str
    span_name: str
    duration_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    state_transitions: list[str] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    cost_usd: float = 0.0
    model: str | None = None  # None when the span set no model
    span_id: str | None = None
    parent_span_id: str | None = None
    start_offset_ms: float = 0.0  # since the start of the run


@dataclass
class RunRecord:
    run_id: str
    nodes: list[NodeRecord] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_duration_ms: float = 0.0
    model: str = field(default_factory=default_model)
    status: str = "ok"  # "ok" | "error"
    error: str | None = None
    timestamp: str = field(default_factory=_utc_iso)  # run start, ISO 8601 UTC

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "total_duration_ms": round(self.total_duration_ms, 2),
            "model": self.model,
            "status": self.status,
            "error": self.error,
            "nodes": [
                {
                    "agent_name": n.agent_name,
                    "span_name": n.span_name,
                    "duration_ms": n.duration_ms,
                    "input_tokens": n.input_tokens,
                    "output_tokens": n.output_tokens,
                    "total_tokens": n.total_tokens,
                    "cost_usd": round(n.cost_usd, 6),
                    "tool_calls": _json_safe(n.tool_calls),
                    "state_transitions": n.state_transitions,
                    "error": n.error,
                    "model": n.model,
                    "span_id": n.span_id,
                    "parent_span_id": n.parent_span_id,
                    "start_offset_ms": n.start_offset_ms,
                    "attributes": _json_safe(n.attributes),
                }
                for n in self.nodes
            ],
        }


def _calc_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    pricing = _price_for(model)
    return (input_tokens / 1000 * pricing["input"]) + (output_tokens / 1000 * pricing["output"])


def spans_to_run_record(spans: list[ReadableSpan]) -> RunRecord | None:
    """Convert a list of spans that share a run.id into a RunRecord."""
    if not spans:
        return None

    # Spans arrive in finish order; show them in the order they started.
    spans = sorted(spans, key=lambda s: s.start_time or 0)
    starts = [s.start_time for s in spans if s.start_time]
    ends = [s.end_time for s in spans if s.end_time]
    run_start = min(starts) if starts else None

    run_id = str((spans[0].attributes or {}).get("run.id", ORPHAN_RUN_ID))
    record = RunRecord(run_id=run_id, timestamp=_utc_iso(run_start))
    tokens_by_model: dict[str, int] = {}
    fallback_model = default_model()

    for span in spans:
        attrs = dict(span.attributes or {})
        agent_name = attrs.get("agent.name", span.name)
        duration_ms = attrs.get("duration_ms")
        if duration_ms is None:
            timed = span.start_time and span.end_time
            duration_ms = round((span.end_time - span.start_time) / 1e6, 2) if timed else 0.0

        # Token counts
        in_tok  = int(attrs.get("llm.input_tokens",  attrs.get("input_tokens",  0)))
        out_tok = int(attrs.get("llm.output_tokens", attrs.get("output_tokens", 0)))
        tot_tok = int(attrs.get("llm.total_tokens",  attrs.get("total_tokens",  in_tok + out_tok)))

        # Tool calls from span events
        tool_calls: list[dict[str, Any]] = []
        state_transitions: list[str] = []
        for event in span.events:
            if event.name == "tool_call":
                tool_calls.append(dict(event.attributes or {}))
            elif event.name == "state_transition":
                state_transitions.append(str((event.attributes or {}).get("transition", "")))

        error_msg = None
        if span.status.status_code.name == "ERROR":
            error_msg = span.status.description or "unknown error"
            record.status = "error"
            record.error = error_msg

        # A span without a model is priced as the default model, not as its neighbours.
        node_model = str(attrs["model"]) if attrs.get("model") else None
        if node_model:
            tokens_by_model[node_model] = tokens_by_model.get(node_model, 0) + tot_tok
        cost = _calc_cost(node_model or fallback_model, in_tok, out_tok)

        node = NodeRecord(
            agent_name=agent_name,
            span_name=span.name,
            duration_ms=float(duration_ms),
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            tool_calls=tool_calls,
            state_transitions=state_transitions,
            attributes={k: v for k, v in attrs.items()
                        if k not in ("agent.name", "run.id", "duration_ms",
                                     "llm.input_tokens", "llm.output_tokens", "llm.total_tokens")},
            error=error_msg,
            cost_usd=cost,
            model=node_model,
            span_id=format(span.context.span_id, "016x") if span.context else None,
            parent_span_id=format(span.parent.span_id, "016x") if span.parent else None,
            start_offset_ms=(round((span.start_time - run_start) / 1e6, 2)
                             if span.start_time and run_start else 0.0),
        )
        record.nodes.append(node)
        record.total_input_tokens  += in_tok
        record.total_output_tokens += out_tok
        record.total_tokens        += tot_tok
        record.total_cost_usd      += cost

    record.model = max(tokens_by_model, key=tokens_by_model.get) if tokens_by_model else fallback_model
    if len(starts) == len(ends) == len(spans):
        # Wall clock: summing would count nested and parallel spans twice.
        record.total_duration_ms = (max(ends) - min(starts)) / 1e6
    else:
        record.total_duration_ms = sum(n.duration_ms for n in record.nodes)
    return record


def group_spans_by_run(spans: list[ReadableSpan]) -> dict[str, list[ReadableSpan]]:
    """Group a flat list of spans by their run.id attribute."""
    groups: dict[str, list[ReadableSpan]] = {}
    for span in spans:
        run_id = str((span.attributes or {}).get("run.id", ORPHAN_RUN_ID))
        groups.setdefault(run_id, []).append(span)
    return groups

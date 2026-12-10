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
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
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


def _pricing() -> dict[str, dict[str, float]]:
    table = dict(PRICING_PER_1K)
    raw = os.environ.get("AW_PRICING_JSON")
    if raw:
        try:
            table.update(json.loads(raw))
        except ValueError:
            pass
    return table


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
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
                    "tool_calls": n.tool_calls,
                    "state_transitions": n.state_transitions,
                    "error": n.error,
                }
                for n in self.nodes
            ],
        }


def _calc_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    table = _pricing()
    pricing = table.get(model, table["default"])
    return (input_tokens / 1000 * pricing["input"]) + (output_tokens / 1000 * pricing["output"])


def spans_to_run_record(spans: list[ReadableSpan]) -> RunRecord | None:
    """Convert a list of spans that share a run.id into a RunRecord."""
    if not spans:
        return None

    run_id = spans[0].attributes.get("run.id", "unknown")
    model = spans[0].attributes.get("model", default_model())
    record = RunRecord(run_id=run_id, model=model)

    for span in spans:
        attrs = dict(span.attributes or {})
        agent_name = attrs.get("agent.name", span.name)
        duration_ms = attrs.get("duration_ms", 0.0)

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

        node_model = attrs.get("model", model)
        cost = _calc_cost(node_model, in_tok, out_tok)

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
        )
        record.nodes.append(node)
        record.total_input_tokens  += in_tok
        record.total_output_tokens += out_tok
        record.total_tokens        += tot_tok
        record.total_cost_usd      += cost
        record.total_duration_ms   += float(duration_ms)

    return record


def group_spans_by_run(spans: list[ReadableSpan]) -> dict[str, list[ReadableSpan]]:
    """Group a flat list of spans by their run.id attribute."""
    groups: dict[str, list[ReadableSpan]] = {}
    for span in spans:
        run_id = str((span.attributes or {}).get("run.id", "orphan"))
        groups.setdefault(run_id, []).append(span)
    return groups

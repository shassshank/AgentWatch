"""
AgentWatch — OpenTelemetry tracer setup.

Configures an OTLP exporter (or a local in-memory exporter for dev) and
exposes a thin wrapper so every LangGraph node can emit spans without
importing OTel internals directly.
"""
from __future__ import annotations

import os
import time
import uuid
from contextlib import contextmanager
from typing import Any, Generator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

# ── Shared in-memory exporter (used in dev + tests) ───────────────────────────
_memory_exporter = InMemorySpanExporter()

_provider: TracerProvider | None = None
_tracer: trace.Tracer | None = None


def setup_tracer(service_name: str = "agentwatch") -> trace.Tracer:
    """Initialise the global TracerProvider.  Call once at startup."""
    global _provider, _tracer

    resource = Resource.create({"service.name": service_name})
    _provider = TracerProvider(resource=resource)

    # Always capture to in-memory (serves the dashboard)
    _provider.add_span_processor(SimpleSpanProcessor(_memory_exporter))

    # Optionally also log to console (set AW_CONSOLE_SPANS=1)
    if os.environ.get("AW_CONSOLE_SPANS", "").strip().lower() in ("1", "true", "yes"):
        _provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(_provider)
    _tracer = trace.get_tracer(service_name)
    return _tracer


def get_tracer() -> trace.Tracer:
    global _tracer
    if _tracer is None:
        _tracer = setup_tracer()
    return _tracer


def get_finished_spans() -> list[Any]:
    """Return all finished spans captured by the in-memory exporter."""
    return _memory_exporter.get_finished_spans()


def clear_spans() -> None:
    _memory_exporter.clear()


@contextmanager
def agent_span(
    name: str,
    agent_name: str,
    run_id: str | None = None,
    attributes: dict[str, Any] | None = None,
) -> Generator[trace.Span, None, None]:
    """
    Context manager that wraps a single agent node execution in an OTel span.

    Usage::

        with agent_span("retriever_node", agent_name="RetrieverAgent", run_id=run_id) as span:
            span.set_attribute("query", query)
            result = run_retrieval(query)
            span.set_attribute("chunks_returned", len(result))
    """
    tracer = get_tracer()
    attrs: dict[str, Any] = {
        "agent.name": agent_name,
        "run.id": run_id or str(uuid.uuid4()),
    }
    if attributes:
        attrs.update(attributes)

    with tracer.start_as_current_span(name, attributes=attrs) as span:
        start = time.perf_counter()
        try:
            yield span
            span.set_status(StatusCode.OK)
        except Exception as exc:
            span.set_status(StatusCode.ERROR, str(exc))
            span.record_exception(exc)
            raise
        finally:
            span.set_attribute("duration_ms", round((time.perf_counter() - start) * 1000, 2))

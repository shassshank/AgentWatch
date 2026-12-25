"""
AgentWatch — OpenTelemetry tracer setup.

Captures finished spans in memory (export_runs() ships them to the API) and
exposes a thin wrapper so every LangGraph node can emit spans without
importing OTel internals directly. Spans are also sent over OTLP/HTTP when
OTEL_EXPORTER_OTLP_ENDPOINT is set and the optional package
opentelemetry-exporter-otlp-proto-http is installed.
"""
from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Generator, Iterable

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
_setup_lock = threading.Lock()
logger = logging.getLogger(__name__)

# (span, run id) of the innermost open agent_span
_current: ContextVar[tuple[trace.Span, str] | None] = ContextVar("agentwatch_current_span", default=None)


def _otlp_processor() -> BatchSpanProcessor | None:
    """OTLP/HTTP export when OTEL_EXPORTER_OTLP_ENDPOINT is set and the exporter is installed."""
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return None
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        return BatchSpanProcessor(OTLPSpanExporter())
    except ImportError:
        logger.warning("OTEL_EXPORTER_OTLP_ENDPOINT is set but opentelemetry-exporter-otlp-proto-http "
                       "is not installed; spans will not be sent over OTLP.")
    except Exception as exc:
        logger.warning("OTLP export is disabled: %s", exc)
    return None


def setup_tracer(service_name: str = "agentwatch") -> trace.Tracer:
    """
    Initialise tracing. Call once at startup; later calls reuse the same
    provider, so spans are never captured twice.

    If the application already installed its own SDK TracerProvider, AgentWatch
    adds its processors to that one instead of replacing it.
    """
    global _provider, _tracer

    with _setup_lock:
        if _provider is None:
            existing = trace.get_tracer_provider()
            if isinstance(existing, TracerProvider):
                provider = existing
            else:
                provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
                trace.set_tracer_provider(provider)

            # Always capture to in-memory (export_runs() reads from here)
            provider.add_span_processor(SimpleSpanProcessor(_memory_exporter))

            # Optionally also log to console (set AW_CONSOLE_SPANS=1)
            if os.environ.get("AW_CONSOLE_SPANS", "").strip().lower() in ("1", "true", "yes"):
                provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

            otlp = _otlp_processor()
            if otlp is not None:
                provider.add_span_processor(otlp)
            _provider = provider

        _tracer = _provider.get_tracer(service_name)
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


def remove_spans(spans: Iterable[Any]) -> None:
    """Drop only the given spans from memory, keeping any that finished since they were read."""
    drop = {id(s) for s in spans}
    with _memory_exporter._lock:
        finished = _memory_exporter._finished_spans  # list or deque, depending on the OTel version
        keep = [s for s in finished if id(s) not in drop]
        finished.clear()
        finished.extend(keep)


def current_agent_span() -> trace.Span | None:
    """The innermost open agent_span in this context, or None."""
    current = _current.get()
    return current[0] if current else None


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

    With run_id=None the span joins the run of the enclosing agent_span, or
    starts a new run if there is none.
    """
    tracer = get_tracer()
    enclosing = _current.get()
    attrs: dict[str, Any] = {"agent.name": agent_name}
    if attributes:
        attrs.update(attributes)
    # Lowest priority last: explicit argument, attributes["run.id"], enclosing run, new run.
    effective_id = str(run_id or attrs.get("run.id") or (enclosing[1] if enclosing else uuid.uuid4()))
    attrs["run.id"] = effective_id

    # Errors are recorded below, so the OTel context manager must not record them again.
    with tracer.start_as_current_span(
        name, attributes=attrs, record_exception=False, set_status_on_exception=False
    ) as span:
        token = _current.set((span, effective_id))
        start = time.perf_counter()
        try:
            yield span
            status = getattr(span, "status", None)
            if status is None or status.status_code is not StatusCode.ERROR:
                span.set_status(StatusCode.OK)
        except Exception as exc:
            span.set_status(StatusCode.ERROR, str(exc) or type(exc).__name__)
            span.record_exception(exc)
            raise
        finally:
            span.set_attribute("duration_ms", round((time.perf_counter() - start) * 1000, 2))
            try:
                _current.reset(token)
            except ValueError:  # generator closed from a different context
                pass

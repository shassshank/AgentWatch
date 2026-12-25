"""
AgentWatch — unit tests for tracing + span processing.

No API key needed. No external calls.
"""
from __future__ import annotations

import json
import sys
import time
import uuid

import pytest
from opentelemetry.sdk.trace import ReadableSpan

import src.tracing.exporter as exporter
import src.tracing.tracer as tracer_module

from src.tracing.tracer import setup_tracer, agent_span, get_finished_spans, clear_spans
from src.tracing.span_processor import group_spans_by_run, spans_to_run_record, _calc_cost


@pytest.fixture(autouse=True)
def reset_spans():
    clear_spans()
    setup_tracer("test-service")
    yield
    clear_spans()


# ── Tracer ────────────────────────────────────────────────────────────────────
def test_agent_span_emits_span():
    run_id = str(uuid.uuid4())
    with agent_span("test_node", agent_name="TestAgent", run_id=run_id):
        pass
    spans = get_finished_spans()
    assert len(spans) >= 1


def test_agent_span_attributes():
    run_id = str(uuid.uuid4())
    with agent_span("attr_node", agent_name="AttrAgent", run_id=run_id,
                    attributes={"custom_key": "custom_val"}):
        pass
    spans = get_finished_spans()
    attrs = dict(spans[-1].attributes or {})
    assert attrs.get("agent.name") == "AttrAgent"
    assert attrs.get("run.id") == run_id
    assert attrs.get("custom_key") == "custom_val"


def test_agent_span_records_duration():
    run_id = str(uuid.uuid4())
    with agent_span("slow_node", agent_name="SlowAgent", run_id=run_id):
        time.sleep(0.05)
    spans = get_finished_spans()
    attrs = dict(spans[-1].attributes or {})
    assert attrs.get("duration_ms", 0) >= 40  # at least 40ms


def test_agent_span_error_recorded():
    run_id = str(uuid.uuid4())
    with pytest.raises(ValueError):
        with agent_span("error_node", agent_name="ErrorAgent", run_id=run_id):
            raise ValueError("boom")
    spans = get_finished_spans()
    assert spans[-1].status.status_code.name == "ERROR"


def test_multiple_spans_same_run():
    run_id = str(uuid.uuid4())
    for name in ["node_a", "node_b", "node_c"]:
        with agent_span(name, agent_name=f"Agent_{name}", run_id=run_id):
            pass
    spans = get_finished_spans()
    run_spans = [s for s in spans if dict(s.attributes or {}).get("run.id") == run_id]
    assert len(run_spans) == 3


# ── Span grouping ─────────────────────────────────────────────────────────────
def test_group_spans_by_run():
    run1, run2 = str(uuid.uuid4()), str(uuid.uuid4())
    with agent_span("n1", agent_name="A", run_id=run1): pass
    with agent_span("n2", agent_name="B", run_id=run1): pass
    with agent_span("n3", agent_name="C", run_id=run2): pass
    spans = get_finished_spans()
    groups = group_spans_by_run(spans)
    assert len(groups[run1]) == 2
    assert len(groups[run2]) == 1


# ── RunRecord construction ────────────────────────────────────────────────────
def test_spans_to_run_record_basic():
    run_id = str(uuid.uuid4())
    with agent_span("r1", agent_name="RA", run_id=run_id,
                    attributes={"llm.input_tokens": 100, "llm.output_tokens": 50}):
        pass
    spans = get_finished_spans()
    run_spans = [s for s in spans if dict(s.attributes or {}).get("run.id") == run_id]
    record = spans_to_run_record(run_spans)
    assert record is not None
    assert record.run_id == run_id
    assert record.total_input_tokens == 100
    assert record.total_output_tokens == 50
    assert record.total_tokens == 150


def test_run_record_cost_calculation():
    run_id = str(uuid.uuid4())
    with agent_span("cost_node", agent_name="CostAgent", run_id=run_id,
                    attributes={"llm.input_tokens": 1000, "llm.output_tokens": 500}):
        pass
    spans = get_finished_spans()
    run_spans = [s for s in spans if dict(s.attributes or {}).get("run.id") == run_id]
    record = spans_to_run_record(run_spans)
    assert record.total_cost_usd > 0


def test_run_record_to_dict():
    run_id = str(uuid.uuid4())
    with agent_span("dict_node", agent_name="DictAgent", run_id=run_id): pass
    spans = get_finished_spans()
    run_spans = [s for s in spans if dict(s.attributes or {}).get("run.id") == run_id]
    record = spans_to_run_record(run_spans)
    d = record.to_dict()
    assert "run_id" in d
    assert "nodes" in d
    assert isinstance(d["nodes"], list)


# ── Pricing ────────────────────────────────────────────────────────────────────
def test_calc_cost_gemini_flash():
    cost = _calc_cost("gemini-2.5-flash", input_tokens=1000, output_tokens=1000)
    assert cost == pytest.approx(0.0028)  # 0.0003 in + 0.0025 out per 1k


def test_calc_cost_zero_tokens():
    cost = _calc_cost("gemini-2.5-flash", input_tokens=0, output_tokens=0)
    assert cost == 0.0


def test_calc_cost_unknown_model():
    cost = _calc_cost("some-unknown-model", input_tokens=1000, output_tokens=1000)
    assert cost > 0  # falls back to default pricing


# ── Regressions ───────────────────────────────────────────────────────────────
def _span(name="n", start=None, end=None, **attrs):
    return ReadableSpan(name=name, attributes=attrs, start_time=start, end_time=end)


def test_run_model_is_the_one_with_most_tokens(monkeypatch):
    monkeypatch.setenv("AW_MODEL", "gemini-2.5-flash-lite")
    record = spans_to_run_record([
        _span("retriever"),
        _span("a", model="gpt-4o-mini", input_tokens=10),
        _span("b", model="gpt-4o", input_tokens=1000),
        _span("c", input_tokens=1000),
    ])
    assert record.model == "gpt-4o"
    assert [n.model for n in record.nodes] == [None, "gpt-4o-mini", "gpt-4o", None]
    assert record.nodes[3].cost_usd == pytest.approx(0.0001)  # default model, not gpt-4o
    assert spans_to_run_record([_span()]).model == "gemini-2.5-flash-lite"


def test_duration_is_wall_clock_and_nodes_sorted():
    ms = 1_000_000
    child = _span("child", start=1010 * ms, end=1050 * ms, duration_ms=40)
    parent = _span("parent", start=1000 * ms, end=1100 * ms, duration_ms=100)
    record = spans_to_run_record([child, parent])
    assert record.total_duration_ms == pytest.approx(100)
    assert [(n.span_name, n.start_offset_ms) for n in record.nodes] == [("parent", 0), ("child", 10)]
    assert record.to_dict()["timestamp"] == "1970-01-01T00:00:01+00:00"
    assert spans_to_run_record([_span(duration_ms=5), _span(duration_ms=7)]).total_duration_ms == 12


def test_missing_run_id_is_orphan_everywhere():
    span = _span()
    [group] = group_spans_by_run([span])
    assert group == spans_to_run_record([span]).run_id == "orphan"


def test_to_dict_node_fields_are_json_safe():
    with agent_span("outer", agent_name="A", attributes={"tags": ["x", "y"], "nan": float("nan")}):
        with agent_span("inner", agent_name="B"):
            pass
    outer, inner = spans_to_run_record(get_finished_spans()).to_dict()["nodes"]
    json.dumps(outer, allow_nan=False)
    assert outer["attributes"]["tags"] == ["x", "y"]
    assert outer["parent_span_id"] is None and inner["parent_span_id"] == outer["span_id"]


@pytest.mark.parametrize("name,base", [
    ("models/gemini-2.5-flash", "gemini-2.5-flash"),
    ("gemini-2.5-flash-lite-001", "gemini-2.5-flash-lite"),
    ("gpt-4o-mini-2024-07-18", "gpt-4o-mini"),
])
def test_model_names_normalised_for_pricing(name, base):
    assert _calc_cost(name, 1000, 1000) == _calc_cost(base, 1000, 1000)


@pytest.mark.parametrize("raw", ["[1]", "nope", "3", '{"gpt-4o": 5}', '{"x": {"input": 1}}',
                                 '{"default": {"input": "a"}}'])
def test_malformed_pricing_ignored(monkeypatch, raw):
    monkeypatch.setenv("AW_PRICING_JSON", raw)
    assert _calc_cost("gpt-4o", 1000, 0) == pytest.approx(0.0025)
    assert _calc_cost("x", 1000, 0) == pytest.approx(0.001)


def test_exception_recorded_once():
    with pytest.raises(ValueError):
        with agent_span("e", agent_name="E"):
            raise ValueError("boom")
    assert [e.name for e in get_finished_spans()[0].events] == ["exception"]


def test_nested_spans_inherit_run_id_and_siblings_do_not():
    with agent_span("outer", agent_name="A"):
        with agent_span("inner", agent_name="B"):
            pass
    with agent_span("other", agent_name="C"):
        pass
    inner, outer, other = [s.attributes["run.id"] for s in get_finished_spans()]
    assert inner == outer != other


def test_setup_tracer_twice_captures_once():
    setup_tracer("one")
    setup_tracer("two")
    with agent_span("n", agent_name="A"):
        pass
    assert len(get_finished_spans()) == 1


def test_otlp_missing_package_warns(monkeypatch, caplog):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.setitem(sys.modules, "opentelemetry.exporter.otlp.proto.http.trace_exporter", None)
    assert tracer_module._otlp_processor() is None
    assert "not installed" in caplog.text


def test_export_failure_keeps_other_runs_and_unexported_spans(monkeypatch):
    def fake_post(path, payload, base=None):
        with agent_span("late", agent_name="L", run_id="late"):
            pass
        return payload["run_id"] == "good"

    monkeypatch.setattr(exporter, "post_json", fake_post)
    for run_id in ("bad/id", "good", "local"):
        with agent_span("n", agent_name="A", run_id=run_id):
            pass
    assert exporter.export_runs() == {"sent": ["good"], "saved_locally": ["local"], "failed": ["bad/id"]}
    assert {s.attributes["run.id"] for s in get_finished_spans()} == {"bad/id", "late"}

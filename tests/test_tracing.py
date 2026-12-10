"""
AgentWatch — unit tests for tracing + span processing.

No API key needed. No external calls.
"""
from __future__ import annotations

import time
import uuid

import pytest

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

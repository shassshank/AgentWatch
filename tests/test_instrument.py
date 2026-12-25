"""@traced and AgentWatchCallback, using LangChain's fake chat models (no API key)."""
from __future__ import annotations

import asyncio

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel, FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

from src.tracing.instrument import AgentWatchCallback, traced
from src.tracing.span_processor import spans_to_run_record
from src.tracing.tracer import agent_span, clear_spans, get_finished_spans


@pytest.fixture(autouse=True)
def reset_spans():
    clear_spans()
    yield
    clear_spans()


@tool
def double(x: int) -> int:
    """Double a number."""
    return x * 2


@tool
def broken(x: int) -> int:
    """Always fails."""
    raise RuntimeError("nope")


def _message(inp=10, out=5, model="gemini-2.5-pro", **kwargs):
    return AIMessage(content="hi", response_metadata={"model_name": model}, usage_metadata={
        "input_tokens": inp, "output_tokens": out, "total_tokens": inp + out}, **kwargs)


def _node():
    [node] = spans_to_run_record(get_finished_spans()).nodes
    return node


def test_traced_sync_async_and_bare():
    @traced("Retriever", name="retrieve")
    def sync_node(state):
        return {"n": state["n"] + 1}

    @traced(agent_name="Generator")
    async def async_node(state):
        return {"n": state["n"] + 2}

    @traced
    def bare(state):
        return state

    state = {"run_id": "r1", "n": 1}
    assert sync_node(state) == {"n": 2}
    assert asyncio.run(async_node(state)) == {"n": 3}
    bare(state)
    record = spans_to_run_record(get_finished_spans())
    assert record.run_id == "r1"
    assert [(n.agent_name, n.span_name) for n in record.nodes] == [
        ("Retriever", "retrieve"), ("Generator", "async_node"), ("bare", "bare")]
    assert {s.attributes["run.id"] for s in get_finished_spans()} == {"r1"}


def test_traced_records_error_and_accepts_non_mapping_state():
    @traced()
    def node(state):
        raise ValueError("boom")

    with pytest.raises(ValueError):
        node(object())
    assert _node().error == "boom"


def test_callback_accumulates_usage_and_picks_main_model():
    llm = FakeMessagesListChatModel(
        responses=[_message(100, 50), _message(1, 1, model="gpt-4o")], callbacks=[AgentWatchCallback()])
    with agent_span("gen", agent_name="G"):
        llm.invoke("a")
        llm.invoke("b")
    node = _node()
    assert (node.input_tokens, node.output_tokens, node.total_tokens) == (101, 51, 152)
    assert node.model == "gemini-2.5-pro"


def test_callback_async_calls_land_on_their_own_spans():
    async def one(run_id, tokens):
        llm = FakeMessagesListChatModel(responses=[_message(tokens, 0)], callbacks=[AgentWatchCallback()])
        with agent_span("gen", agent_name="G", run_id=run_id):
            await llm.ainvoke("a")

    async def main():
        await asyncio.gather(one("a", 1), one("b", 2))

    asyncio.run(main())
    got = {s.attributes["run.id"]: s.attributes["llm.input_tokens"] for s in get_finished_spans()}
    assert got == {"a": 1, "b": 2}


def test_callback_missing_usage_and_no_span():
    llm = FakeListChatModel(responses=["x"], callbacks=[AgentWatchCallback()])
    llm.invoke("outside any span")
    with agent_span("gen", agent_name="G"):
        llm.invoke("a")
    node = _node()
    assert node.total_tokens == 0 and node.error is None


def test_requested_tool_calls_counted_once():
    calls = [{"name": "double", "args": {"x": i}, "id": f"c{i}", "type": "tool_call"} for i in range(3)]
    cb = AgentWatchCallback()
    llm = FakeMessagesListChatModel(responses=[_message(tool_calls=calls)], callbacks=[cb])
    with agent_span("gen", agent_name="G"):
        message = llm.invoke("a")
        double.batch(message.tool_calls, config={"callbacks": [cb]})
    assert [c["tool_call_id"] for c in _node().tool_calls] == ["c0", "c1", "c2"]
    results = [e for e in get_finished_spans()[0].events if e.name == "tool_result"]
    assert sorted(e.attributes["output"] for e in results) == ["0", "2", "4"]


def test_direct_parallel_tools_and_errors():
    config = {"callbacks": [AgentWatchCallback()]}
    with agent_span("tools", agent_name="T"):
        RunnableLambda(lambda _: double.batch([{"x": 1}, {"x": 2}], config=config)).invoke(None)
        with pytest.raises(RuntimeError):
            broken.invoke({"x": 1}, config=config)
    calls = _node().tool_calls
    assert sorted(c.get("output", c.get("error")) for c in calls) == ["2", "4", "nope"]

"""
Automatic instrumentation for LangGraph nodes and LangChain models.

    @traced(agent_name="GeneratorAgent")
    def generate(state):
        return {"answer": llm.invoke(state["question"]).content}

    llm = ChatGoogleGenerativeAI(model=..., callbacks=[AgentWatchCallback()])

`traced` opens an agent_span around the node; `AgentWatchCallback` adds token
usage, model and tool calls to whichever agent_span is open. Do not also set
the llm.* token attributes by hand on that span: they would be added up.
"""
from __future__ import annotations

import functools
import inspect
import json
import threading
from collections.abc import Mapping
from typing import Any, Callable
from weakref import WeakKeyDictionary

from src.tracing.tracer import agent_span, current_agent_span

try:
    from langchain_core.callbacks import BaseCallbackHandler
except ImportError:  # `traced` works without LangChain
    BaseCallbackHandler = None  # type: ignore[assignment,misc]

MAX_TEXT = 2000


def _state_run_id(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str | None:
    # args[:2] so that methods (self, state) work too
    for candidate in (*args[:2], kwargs.get("state")):
        if isinstance(candidate, Mapping) and candidate.get("run_id"):
            return str(candidate["run_id"])
    return None


def traced(agent_name: str | Callable[..., Any] | None = None, name: str | None = None) -> Callable[..., Any]:
    """
    Trace a sync or async LangGraph node: @traced, @traced() or @traced("Agent", name="span").

    agent_name and name default to the function's name. The run id comes from
    state["run_id"]; without one the span joins the enclosing agent_span's run.
    """
    if callable(agent_name):
        return traced()(agent_name)

    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        span_name = name or getattr(fn, "__name__", type(fn).__name__)
        agent = agent_name or span_name

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with agent_span(span_name, agent_name=agent, run_id=_state_run_id(args, kwargs)):
                    return await fn(*args, **kwargs)
            return async_wrapper

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with agent_span(span_name, agent_name=agent, run_id=_state_run_id(args, kwargs)):
                return fn(*args, **kwargs)
        return wrapper

    return decorate


def _text(value: Any) -> str:
    if not isinstance(value, str):
        try:
            value = json.dumps(value, default=str)
        except (TypeError, ValueError):
            value = str(value)
    return value[:MAX_TEXT]


def _first(source: Any, *keys: str) -> Any:
    if isinstance(source, Mapping):
        for key in keys:
            if source.get(key):
                return source[key]
    return None


def _counts(usage: Any) -> tuple[int, int, int] | None:
    """(input, output, total) from any common usage dict, or None if there is none."""
    if not isinstance(usage, Mapping) or not usage:
        return None
    inp = int(_first(usage, "input_tokens", "prompt_tokens") or 0)
    out = int(_first(usage, "output_tokens", "completion_tokens") or 0)
    return inp, out, int(usage.get("total_tokens") or inp + out)


# Guards the read-add-write on span attributes, which parallel model calls share.
_lock = threading.Lock()
_tokens_by_model: WeakKeyDictionary[Any, dict[str, int]] = WeakKeyDictionary()


def _add_usage(span: Any, usage: tuple[int, int, int] | None, model: str | None) -> None:
    with _lock:
        if usage:
            attrs = getattr(span, "attributes", None) or {}
            for key, count in zip(("llm.input_tokens", "llm.output_tokens", "llm.total_tokens"), usage):
                span.set_attribute(key, int(attrs.get(key, 0)) + count)
        if model:
            # One span holds one model: the one with the most tokens.
            tally = _tokens_by_model.setdefault(span, {})
            tally[model] = tally.get(model, 0) + (usage[2] if usage else 0)
            span.set_attribute("model", max(tally, key=tally.get))


class AgentWatchCallback(BaseCallbackHandler or object):  # type: ignore[misc]
    """
    LangChain callback that records usage, model and tool calls on the open agent_span.

    Every tool call appears once as a "tool_call" event. A call the model
    requested is recorded when the model answers; running it then adds a
    "tool_result" event. Outside an agent_span the callback does nothing.
    """

    # Run in the caller's context, so async calls see the right span.
    run_inline = True

    def __init__(self) -> None:
        if BaseCallbackHandler is None:
            raise ImportError("AgentWatchCallback needs langchain-core: pip install langchain-core")
        super().__init__()
        self._llms: dict[Any, tuple[Any, str | None]] = {}
        self._tools: dict[Any, tuple[Any, dict[str, str], str | None]] = {}
        self._requested: set[str] = set()

    # ── Models ────────────────────────────────────────────────────────────────
    def _llm_start(self, run_id: Any, kwargs: dict[str, Any]) -> None:
        span = current_agent_span()
        if span is not None:
            model = (_first(kwargs.get("invocation_params"), "model", "model_name")
                     or _first(kwargs.get("metadata"), "ls_model_name"))
            self._llms[run_id] = (span, model)

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: Any, **kwargs: Any) -> None:
        self._llm_start(run_id, kwargs)

    def on_llm_start(self, serialized: Any, prompts: Any, *, run_id: Any, **kwargs: Any) -> None:
        self._llm_start(run_id, kwargs)

    def on_llm_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        self._llms.pop(run_id, None)

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        span, model = self._llms.pop(run_id, (None, None))
        if span is None:
            return
        llm_output = getattr(response, "llm_output", None) or {}
        found: list[tuple[int, int, int]] = []
        calls: list[Any] = []
        for candidates in response.generations or []:
            prompt_usage = None
            for generation in candidates:
                message = getattr(generation, "message", None)
                # Alternative answers to one prompt all repeat the same usage: take it once.
                prompt_usage = prompt_usage or _counts(getattr(message, "usage_metadata", None))
                model = _first(getattr(message, "response_metadata", None), "model_name", "model") or model
                calls.extend(getattr(message, "tool_calls", None) or [])
            if prompt_usage:
                found.append(prompt_usage)
        if found:
            usage = tuple(sum(column) for column in zip(*found))
        else:
            usage = _counts(_first(llm_output, "token_usage", "usage"))
        model = _first(llm_output, "model_name", "model") or model
        _add_usage(span, usage, str(model) if model else None)  # type: ignore[arg-type]

        for call in calls:
            attrs = {"tool": str(call.get("name") or "tool"), "input": _text(call.get("args"))}
            if call.get("id"):
                attrs["tool_call_id"] = str(call["id"])
                self._requested.add(attrs["tool_call_id"])
            span.add_event("tool_call", attrs)

    # ── Tools ─────────────────────────────────────────────────────────────────
    def on_tool_start(self, serialized: Any, input_str: str, *, run_id: Any, **kwargs: Any) -> None:
        span = current_agent_span()
        if span is not None:
            tool = kwargs.get("name") or _first(serialized, "name") or "tool"
            self._tools[run_id] = (span, {"tool": str(tool), "input": _text(input_str)},
                                   kwargs.get("tool_call_id"))

    def _tool_done(self, run_id: Any, call_id: Any, extra: dict[str, str]) -> None:
        span, attrs, started_id = self._tools.pop(run_id, (None, {}, None))
        if span is None:
            return
        call_id = started_id or call_id
        if call_id:
            attrs["tool_call_id"] = str(call_id)
        requested = str(call_id) in self._requested
        self._requested.discard(str(call_id))
        span.add_event("tool_result" if requested else "tool_call", {**attrs, **extra})

    def on_tool_end(self, output: Any, *, run_id: Any, **kwargs: Any) -> None:
        self._tool_done(run_id, getattr(output, "tool_call_id", None),
                        {"output": _text(getattr(output, "content", output))})

    def on_tool_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        self._tool_done(run_id, None, {"error": _text(str(error) or type(error).__name__)})

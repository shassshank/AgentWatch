"""
Send a sample trace to AgentWatch. No API key or LLM call needed.

Records a 2-step run (retriever -> generator) with token counts and tool calls,
then sends it to the API. Open the dashboard's Live Traces tab to see it.

Run from the repository root:
    python examples/hello_trace.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tracing.exporter import export_runs
from src.tracing.tracer import agent_span, setup_tracer

setup_tracer("agentwatch-hello")

with agent_span("retriever", agent_name="RetrieverAgent", run_id="hello-agentwatch") as span:
    span.add_event("tool_call", {"tool": "search", "k": 5})
    span.add_event("state_transition", {"transition": "retriever -> generator"})

with agent_span("generator", agent_name="GeneratorAgent", run_id="hello-agentwatch",
                attributes={"llm.input_tokens": 120, "llm.output_tokens": 40}):
    pass

result = export_runs()
if result["sent"]:
    print("Sent run 'hello-agentwatch' to the API. Open http://localhost:8501 > Live Traces.")
else:
    print("API not reachable; saved run 'hello-agentwatch' to the data folder instead.")

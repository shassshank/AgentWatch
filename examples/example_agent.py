"""
Example: Instrument a simple LangGraph agent with AgentWatch tracing.

This demo creates a 3-node LangGraph DAG and wraps each node with
`agent_span()` so AgentWatch captures token usage, latency, and tool calls.

Run (with the API running, or not — runs fall back to the shared data folder):
    python examples/example_agent.py

At the end it calls export_runs(), which sends the captured run to the
API (POST /runs). Then open the dashboard at http://localhost:8501.
"""
from __future__ import annotations

import os
import sys
import uuid
from typing import TypedDict

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()

from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from src.config import default_model
from src.eval.judge import response_text
from src.tracing.exporter import export_runs
from src.tracing.tracer import setup_tracer, agent_span

setup_tracer("agentwatch-example")


# ── Shared state ───────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    query: str
    retrieved_context: str
    answer: str
    run_id: str


# ── Nodes ──────────────────────────────────────────────────────────────────────
def retriever_node(state: AgentState) -> AgentState:
    run_id = state["run_id"]
    with agent_span("retriever_node", agent_name="RetrieverAgent", run_id=run_id) as span:
        span.set_attribute("query", state["query"])
        # Simulated retrieval (replace with real ChromaDB / BM25 call)
        context = f"[Context for: {state['query']}] Article 4.2 states that all agents must log tokens."
        span.set_attribute("chunks_returned", 3)
        # Record a simulated tool call event
        span.add_event("tool_call", {"tool": "chromadb_search", "k": 5})
        span.add_event("tool_call", {"tool": "bm25_search",     "k": 5})
        span.add_event("state_transition", {"transition": "retriever → generator"})
    return {**state, "retrieved_context": context}


def generator_node(state: AgentState) -> AgentState:
    run_id = state["run_id"]
    model = default_model()
    llm = ChatGoogleGenerativeAI(
        model=model,
        temperature=0.2,
        google_api_key=os.environ.get("GOOGLE_API_KEY"),
    )
    with agent_span("generator_node", agent_name="GeneratorAgent", run_id=run_id) as span:
        span.set_attribute("model", model)
        messages = [HumanMessage(content=f"Question: {state['query']}\nContext: {state['retrieved_context']}\nAnswer:")]
        response = llm.invoke(messages)
        answer = response_text(response.content)

        # Extract token usage if available
        usage = getattr(response, "usage_metadata", None)
        if usage:
            span.set_attribute("llm.input_tokens",  usage.get("input_tokens", 0))
            span.set_attribute("llm.output_tokens", usage.get("output_tokens", 0))
            span.set_attribute("llm.total_tokens",  usage.get("total_tokens", 0))
        else:
            # Estimate: ~4 chars/token
            in_est  = len(str(messages)) // 4
            out_est = len(answer) // 4
            span.set_attribute("llm.input_tokens",  in_est)
            span.set_attribute("llm.output_tokens", out_est)
            span.set_attribute("llm.total_tokens",  in_est + out_est)

        span.add_event("state_transition", {"transition": "generator → verifier"})
    return {**state, "answer": answer}


def verifier_node(state: AgentState) -> AgentState:
    run_id = state["run_id"]
    with agent_span("verifier_node", agent_name="VerifierAgent", run_id=run_id) as span:
        span.set_attribute("answer_length", len(state["answer"]))
        # Simple heuristic check (replace with real verification)
        has_citation = "article" in state["answer"].lower() or "section" in state["answer"].lower()
        span.set_attribute("citation_found", has_citation)
        if not has_citation:
            span.add_event("tool_call", {"tool": "citation_checker", "result": "no_citation"})
    return state


# ── Build graph ────────────────────────────────────────────────────────────────
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("retriever", retriever_node)
    g.add_node("generator", generator_node)
    g.add_node("verifier",  verifier_node)
    g.set_entry_point("retriever")
    g.add_edge("retriever", "generator")
    g.add_edge("generator", "verifier")
    g.add_edge("verifier",  END)
    return g.compile()


# ── Run ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    graph = build_graph()
    run_id = str(uuid.uuid4())

    print(f"Running agent — run_id: {run_id}")
    result = graph.invoke({
        "query":    "What are the token logging requirements for AI agents?",
        "retrieved_context": "",
        "answer":   "",
        "run_id":   run_id,
    })

    print(f"\nAnswer: {result['answer'][:200]}…")

    exported = export_runs()
    if exported["sent"]:
        print(f"\n✅ Run sent to the AgentWatch API: {', '.join(exported['sent'])}")
    if exported["saved_locally"]:
        print(f"\n⚠️  API unreachable — run saved to the data folder instead: {', '.join(exported['saved_locally'])}")
    print("   View it at: http://localhost:8501")

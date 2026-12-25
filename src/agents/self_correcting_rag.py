"""
Self-correcting RAG: retriever -> generator -> critic, with a query rewrite
loop when the critic rejects the answer, and an honest abstention at the cap.

The default components are offline and deterministic (no tokens are reported).
"""
from __future__ import annotations

import re
import uuid
from typing import Callable, TypedDict

from langgraph.graph import END, StateGraph

from src.tracing.tracer import agent_span

ABSTAIN = "I don't know: I could not find a grounded answer in the available documents."

DOCUMENTS = [
    "AgentWatch records token usage, latency and tool calls for every LangGraph node.",
    "Cost per request is calculated from token counts and per-model pricing.",
    "The LLM judge scores faithfulness, answer relevance, context recall and hallucination.",
    "Runs are saved to the local data folder when the API is unreachable.",
]

_STOP = set("a an and are as at be by can do does for from how i in is it its me of on or "
            "please tell the their this to was what when where which who why with".split())


def _terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


def retrieve(query: str) -> list[str]:
    """Keyword overlap retrieval: top 2 documents sharing a term with the query."""
    q = _terms(query)
    ranked = sorted(DOCUMENTS, key=lambda d: len(q & _terms(d)), reverse=True)
    return [d for d in ranked[:2] if q & _terms(d)]


def generate(question: str, docs: list[str]) -> str:
    """Extractive answer: the best matching retrieved document."""
    q = _terms(question)
    return max(docs, key=lambda d: len(q & _terms(d))) if docs else ""


def critique(question: str, answer: str, docs: list[str]) -> bool:
    """Lexical grounding: answer comes from the docs and covers half the question terms."""
    q = _terms(question)
    if not answer or not q:
        return False
    supported = _terms(answer) <= _terms(" ".join(docs))
    return supported and len(q & _terms(answer)) * 2 >= len(q)


def rewrite(question: str, query: str) -> str:
    """Drop filler words from the question."""
    return " ".join(sorted(_terms(question)))


class RAGState(TypedDict):
    question: str
    query: str
    docs: list[str]
    answer: str
    grounded: bool
    attempts: int
    abstained: bool
    run_id: str


def build_graph(retrieve: Callable = retrieve, generate: Callable = generate,
                critique: Callable = critique, rewrite: Callable = rewrite, max_attempts: int = 2):
    """max_attempts counts retrieve/generate/critique passes (at least 1)."""

    def retriever_node(state: RAGState) -> dict:
        with agent_span("retriever_node", agent_name="RetrieverAgent", run_id=state["run_id"]) as span:
            docs = retrieve(state["query"])
            span.add_event("tool_call", {"tool": "retrieve", "query": state["query"], "results": len(docs)})
            span.add_event("state_transition", {"transition": "retriever -> generator"})
        return {"docs": docs}

    def generator_node(state: RAGState) -> dict:
        with agent_span("generator_node", agent_name="GeneratorAgent", run_id=state["run_id"]) as span:
            answer = generate(state["question"], state["docs"])
            span.add_event("tool_call", {"tool": "generate", "documents": len(state["docs"])})
            span.add_event("state_transition", {"transition": "generator -> critic"})
        return {"answer": answer}

    def critic_node(state: RAGState) -> dict:
        with agent_span("critic_node", agent_name="CriticAgent", run_id=state["run_id"]) as span:
            grounded = bool(critique(state["question"], state["answer"], state["docs"]))
            attempts = state["attempts"] + 1
            abstain = not grounded and attempts >= max_attempts
            span.add_event("tool_call", {"tool": "critique", "grounded": grounded, "attempt": attempts})
            target = "end" if grounded else "abstain" if abstain else "rewriter"
            span.add_event("state_transition", {"transition": f"critic -> {target}"})
        update = {"grounded": grounded, "attempts": attempts, "abstained": abstain}
        if abstain:
            update["answer"] = ABSTAIN
        return update

    def rewriter_node(state: RAGState) -> dict:
        with agent_span("rewriter_node", agent_name="RewriterAgent", run_id=state["run_id"]) as span:
            query = rewrite(state["question"], state["query"])
            span.add_event("tool_call", {"tool": "rewrite", "query": query})
            span.add_event("state_transition", {"transition": "rewriter -> retriever"})
        return {"query": query}

    g = StateGraph(RAGState)
    g.add_node("retriever", retriever_node)
    g.add_node("generator", generator_node)
    g.add_node("critic", critic_node)
    g.add_node("rewriter", rewriter_node)
    g.set_entry_point("retriever")
    g.add_edge("retriever", "generator")
    g.add_edge("generator", "critic")
    g.add_conditional_edges("critic", lambda s: "end" if s["grounded"] or s["abstained"] else "rewrite",
                            {"end": END, "rewrite": "rewriter"})
    g.add_edge("rewriter", "retriever")
    return g.compile()


def run_agent(question: str, *, retrieve: Callable = retrieve, generate: Callable = generate,
              critique: Callable = critique, rewrite: Callable = rewrite,
              max_attempts: int = 2, run_id: str | None = None) -> dict:
    """Run the graph once and return its final state."""
    graph = build_graph(retrieve, generate, critique, rewrite, max_attempts)
    state = {"question": question, "query": question, "docs": [], "answer": "", "grounded": False,
             "attempts": 0, "abstained": False, "run_id": run_id or str(uuid.uuid4())}
    return graph.invoke(state, {"recursion_limit": 4 * max(max_attempts, 1) + 5})

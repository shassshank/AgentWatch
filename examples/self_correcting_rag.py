"""
Self-correcting RAG with AgentWatch tracing and run diagnosis.

    python examples/self_correcting_rag.py          # offline, no API key
    python examples/self_correcting_rag.py --live   # Gemini, needs GOOGLE_API_KEY
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from src.agents.diagnoser import diagnose_run
from src.agents.self_correcting_rag import run_agent
from src.config import default_model
from src.tracing.exporter import export_runs
from src.tracing.span_processor import group_spans_by_run, spans_to_run_record
from src.tracing.tracer import get_finished_spans, get_tracer, setup_tracer

QUESTIONS = [
    "How is cost per request calculated?",           # grounded on the first pass
    "What is the airspeed of an unladen swallow?",   # retries, then abstains
]


def live_components() -> dict:
    """Gemini generator, critic and rewriter; token usage is read from the responses."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    from opentelemetry import trace

    from src.eval.judge import response_text

    model = default_model()
    llm = ChatGoogleGenerativeAI(model=model, temperature=0,
                                 google_api_key=os.environ["GOOGLE_API_KEY"])

    def ask(prompt: str) -> str:
        response = llm.invoke(prompt)
        span = trace.get_current_span()
        span.set_attribute("model", model)
        usage = getattr(response, "usage_metadata", None)
        if usage:
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                span.set_attribute(f"llm.{key}", usage.get(key, 0))
        return response_text(response.content).strip()

    return {
        "generate": lambda q, docs: ask(f"Answer only from this context.\nContext: {docs}\nQuestion: {q}"),
        "critique": lambda q, a, docs: ask(
            "Is the answer fully supported by the context and does it answer the question? "
            f"Reply YES or NO.\nContext: {docs}\nQuestion: {q}\nAnswer: {a}").upper().startswith("YES"),
        "rewrite": lambda q, query: ask(f"Rewrite as a short search query, reply with it only: {q}"),
    }


def main() -> None:
    live = "--live" in sys.argv
    if live and not os.environ.get("GOOGLE_API_KEY"):
        sys.exit("--live requires GOOGLE_API_KEY")
    setup_tracer("agentwatch-rag")
    components = live_components() if live else {}

    results = [run_agent(q, **components) for q in QUESTIONS]
    # Build records before export_runs(), which may drain the span buffer.
    groups = group_spans_by_run(list(get_finished_spans()))
    records = {rid: spans_to_run_record(spans).to_dict() for rid, spans in groups.items()}

    exported = export_runs()
    print(f"Exported: {len(exported['sent'])} sent, {len(exported['saved_locally'])} saved locally")

    for result in results:
        report = diagnose_run(records[result["run_id"]], use_llm=live)
        print(f"\nQ: {result['question']}\nA: {result['answer']}")
        print(f"attempts={result['attempts']} abstained={result['abstained']}")
        print(f"health={report['health']} ({report['source']}): {report['summary']}")
        for f in report["findings"]:
            print(f"  [{f['severity']}] {f['rule']}: {f['message']}")


if __name__ == "__main__":
    main()

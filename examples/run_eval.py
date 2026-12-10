"""
Example: run a RAG evaluation and send it to AgentWatch.

Answers a small test set with Gemini over a tiny in-file document set, scores
every answer with the LLM judge, and sends the EvalRun to the API
(POST /evals). If the API is unreachable it saves to the shared data folder.
Results appear in the dashboard's "RAG Eval" and "Hallucination" tabs.

Run:
    python examples/run_eval.py                  # compares the "default" and "strict" prompts
    python examples/run_eval.py --variant strict

Each sample makes two Gemini calls (answer + judge), well within the free tier.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from src.client import post_json
from src.config import default_model
from src.eval.harness import run_eval, save_eval_run
from src.eval.judge import response_text

DOCUMENTS = [
    "Article 4.2: Every AI agent must log input and output token counts for each model call.",
    "Article 4.3: Token logs must be retained for at least 90 days and be exportable as JSON.",
    "Article 5.1: Agents that call external tools must record the tool name and its arguments.",
    "Article 6.4: A run that ends in an error must record the error message and the failing step.",
    "Article 7.2: Cost reports must be calculated from logged token counts and published model prices.",
]

TEST_SET = [
    {"question": "What must an AI agent log for each model call?",
     "expected": "Input and output token counts (Article 4.2)."},
    {"question": "How long must token logs be kept?",
     "expected": "At least 90 days, exportable as JSON (Article 4.3)."},
    {"question": "What must be recorded when an agent calls an external tool?",
     "expected": "The tool name and its arguments (Article 5.1)."},
    {"question": "Which programming language must agents be written in?",
     "expected": "The documents do not say; a good answer admits that."},
]

PROMPTS = {
    "default": "Answer the question using the context.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:",
    "strict": (
        "Answer ONLY from the context below and cite the article number. "
        "If the context does not contain the answer, say you don't know.\n\n"
        "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    ),
}


def retrieve(question: str, k: int = 2) -> str:
    """Rank documents by word overlap with the question (a stand-in for a vector store)."""
    words = set(re.findall(r"[a-z]+", question.lower()))
    ranked = sorted(DOCUMENTS, key=lambda d: len(words & set(re.findall(r"[a-z]+", d.lower()))), reverse=True)
    return "\n".join(ranked[:k])


def make_pipeline(variant: str):
    from langchain_core.messages import HumanMessage
    from langchain_google_genai import ChatGoogleGenerativeAI

    llm = ChatGoogleGenerativeAI(
        model=default_model(),
        temperature=0.2,
        google_api_key=os.environ.get("GOOGLE_API_KEY"),
    )

    def pipeline(question: str) -> dict[str, str]:
        context = retrieve(question)
        prompt = PROMPTS[variant].format(context=context, question=question)
        answer = response_text(llm.invoke([HumanMessage(content=prompt)]).content)
        return {"answer": answer, "context": context}

    return pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=[*PROMPTS, "both"], default="both")
    args = parser.parse_args()

    if not os.environ.get("GOOGLE_API_KEY"):
        sys.exit("GOOGLE_API_KEY is not set (copy .env.example to .env and add your key).")

    variants = list(PROMPTS) if args.variant == "both" else [args.variant]
    for variant in variants:
        print(f"Evaluating prompt variant {variant!r} on {len(TEST_SET)} questions…")
        eval_run = run_eval(
            TEST_SET,
            make_pipeline(variant),
            label=f"demo-{variant}",
            prompt_variant=variant,
            retrieval_strategy="keyword",
        )
        failed = len(eval_run.samples) - eval_run.scored_count
        print(f"  avg overall {eval_run.avg_overall:.2f}/10 · hallucination rate {eval_run.hallucination_rate:.0%}"
              + (f" · {failed} sample(s) failed to score" if failed else ""))
        if post_json("/evals", eval_run.to_dict()):
            print(f"  ✅ Sent to the AgentWatch API as {eval_run.run_id}")
        else:
            path = save_eval_run(eval_run)
            print(f"  ⚠️  API unreachable — saved to {path}")
    print("View results at: http://localhost:8501 (RAG Eval and Hallucination tabs)")


if __name__ == "__main__":
    main()

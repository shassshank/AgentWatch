"""
LLM-as-judge scoring for RAG outputs.

Evaluates a (question, context, answer) triple across 5 dimensions:
  - faithfulness   : Is every claim in the answer grounded in the context?
  - answer_relevance: Does the answer actually address the question?
  - context_recall : Does the context contain what's needed to answer?
  - hallucination  : Are there claims in the answer absent from context?
  - overall        : Holistic quality score

All scores are 0–10. A confidence flag is also returned.

Uses Google Gemini API (free tier) for all scoring calls.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

from src.config import default_model


def judge_model() -> str:
    return os.environ.get("AW_JUDGE_MODEL") or default_model()

JUDGE_PROMPT = """You are an objective LLM evaluator. Score the following RAG output.

QUESTION: {question}

RETRIEVED CONTEXT:
{context}

GENERATED ANSWER:
{answer}

Return a JSON object with exactly these keys:
{{
  "faithfulness": <0-10>,
  "answer_relevance": <0-10>,
  "context_recall": <0-10>,
  "hallucination_score": <0-10 where 0=no hallucination, 10=severe>,
  "overall": <0-10>,
  "reasoning": "<one sentence per dimension>",
  "hallucinated_claims": ["<claim 1>", "<claim 2>"]
}}

Be strict. A score of 10 requires perfection. Return only valid JSON."""


@dataclass
class JudgeResult:
    faithfulness: float = 0.0
    answer_relevance: float = 0.0
    context_recall: float = 0.0
    hallucination_score: float = 0.0
    overall: float = 0.0
    reasoning: str = ""
    hallucinated_claims: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "faithfulness": self.faithfulness,
            "answer_relevance": self.answer_relevance,
            "context_recall": self.context_recall,
            "hallucination_score": self.hallucination_score,
            "overall": self.overall,
            "reasoning": self.reasoning,
            "hallucinated_claims": self.hallucinated_claims,
            "error": self.error,
        }


def response_text(content: Any) -> str:
    """LangChain may return a string or a list of content blocks; flatten to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type", "text") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


def _clamp(value: Any) -> float:
    try:
        return max(0.0, min(10.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def parse_judge_output(raw: str) -> JudgeResult:
    """Extract the first JSON object from the judge's reply, tolerating fences and surrounding prose."""
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"Judge reply contained no JSON object: {raw[:200]!r}")
    data = json.loads(raw[start:end + 1])
    claims = data.get("hallucinated_claims") or []
    if not isinstance(claims, list):
        claims = [claims]
    return JudgeResult(
        faithfulness=_clamp(data.get("faithfulness", 0)),
        answer_relevance=_clamp(data.get("answer_relevance", 0)),
        context_recall=_clamp(data.get("context_recall", 0)),
        hallucination_score=_clamp(data.get("hallucination_score", 0)),
        overall=_clamp(data.get("overall", 0)),
        reasoning=str(data.get("reasoning", "")),
        hallucinated_claims=[str(c) for c in claims if str(c).strip()],
    )


def score(question: str, context: str, answer: str) -> JudgeResult:
    """
    Run LLM-as-judge scoring on a single (question, context, answer) triple.

    Returns a JudgeResult with per-dimension scores and hallucination flags.
    Never raises: failures come back as JudgeResult(error=...).
    """
    try:
        # Imported lazily so the API and tests load without the Gemini client installed.
        from langchain_core.messages import HumanMessage
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=judge_model(),
            temperature=0,
            google_api_key=os.environ.get("GOOGLE_API_KEY"),
        )
        prompt = JUDGE_PROMPT.format(
            question=question,
            context=context[:4000],  # trim to avoid token overrun
            answer=answer,
        )
        response = llm.invoke([HumanMessage(content=prompt)])
        return parse_judge_output(response_text(response.content))
    except Exception as exc:
        return JudgeResult(error=str(exc))


def batch_score(
    samples: list[dict],  # each: {"question": ..., "context": ..., "answer": ...}
) -> list[JudgeResult]:
    """Score multiple samples. Returns list aligned with input."""
    return [score(s["question"], s["context"], s["answer"]) for s in samples]

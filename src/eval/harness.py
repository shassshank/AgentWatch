"""
RAG evaluation harness — runs a test suite of (question, expected_answer)
pairs through an agent pipeline, scores each output with the LLM judge,
and persists an EvalRun record for comparison in the dashboard.

See examples/run_eval.py for a runnable end-to-end example.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.config import default_model, evals_dir, is_valid_run_id
from src.eval.judge import JudgeResult, score

EvalSample = dict  # {"question": str, "context": str, "expected": str}
Scorer = Callable[[str, str, str], JudgeResult]

HALLUCINATION_THRESHOLD = 5.0  # hallucination_score above this flags the sample


@dataclass
class EvalRun:
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    label: str = "eval"
    model: str = field(default_factory=default_model)
    prompt_variant: str = "default"
    retrieval_strategy: str = "hybrid"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    samples: list[dict[str, Any]] = field(default_factory=list)

    # Aggregate metrics (filled after scoring; computed over successfully scored samples)
    avg_faithfulness: float = 0.0
    avg_answer_relevance: float = 0.0
    avg_context_recall: float = 0.0
    avg_hallucination_score: float = 0.0
    avg_overall: float = 0.0
    hallucination_rate: float = 0.0  # fraction of scored samples with hallucination_score > 5
    scored_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "label": self.label,
            "model": self.model,
            "prompt_variant": self.prompt_variant,
            "retrieval_strategy": self.retrieval_strategy,
            "timestamp": self.timestamp,
            "sample_count": len(self.samples),
            "scored_count": self.scored_count,
            "avg_faithfulness": round(self.avg_faithfulness, 2),
            "avg_answer_relevance": round(self.avg_answer_relevance, 2),
            "avg_context_recall": round(self.avg_context_recall, 2),
            "avg_hallucination_score": round(self.avg_hallucination_score, 2),
            "avg_overall": round(self.avg_overall, 2),
            "hallucination_rate": round(self.hallucination_rate, 3),
            "samples": self.samples,
        }


def run_eval(
    test_set: list[EvalSample],
    pipeline_fn: Callable[[str], dict[str, str]],
    label: str = "eval",
    model: str | None = None,
    prompt_variant: str = "default",
    retrieval_strategy: str = "hybrid",
    scorer: Scorer | None = None,
) -> EvalRun:
    """
    Run an evaluation.

    Args:
        test_set: List of {"question": ..., "context": ..., "expected": ...} dicts.
                  context is a fallback when the pipeline returns none; expected is kept for reference.
        pipeline_fn: Callable that takes a question string and returns
                     {"answer": str, "context": str}.  Wrap your agent here.
        label: Human-readable name for this run (shown in dashboard).
        scorer: Override the LLM judge (defaults to src.eval.judge.score).

    Returns:
        An EvalRun with per-sample JudgeResult scores and aggregate metrics.
    """
    judge = scorer or score
    eval_run = EvalRun(
        label=label,
        model=model or default_model(),
        prompt_variant=prompt_variant,
        retrieval_strategy=retrieval_strategy,
    )

    scored_samples: list[dict[str, Any]] = []
    for sample in test_set:
        question = sample["question"]
        pipeline_error = None
        try:
            out = pipeline_fn(question)
            answer = str(out.get("answer", ""))
            context = str(out.get("context") or sample.get("context", ""))
        except Exception as exc:
            answer, context, pipeline_error = "", "", str(exc)

        if pipeline_error:
            result = JudgeResult(error=f"pipeline failed: {pipeline_error}")
        else:
            result = judge(question, context, answer)

        scored_samples.append({
            "question": question,
            "expected": sample.get("expected", ""),
            "answer": answer,
            "context_snippet": context[:300],
            "pipeline_error": pipeline_error,
            "scores": result.to_dict(),
        })

    eval_run.samples = scored_samples
    ok = [s["scores"] for s in scored_samples if s["scores"].get("error") is None]
    eval_run.scored_count = len(ok)

    def _avg(key: str) -> float:
        return sum(s[key] for s in ok) / len(ok) if ok else 0.0

    eval_run.avg_faithfulness        = _avg("faithfulness")
    eval_run.avg_answer_relevance    = _avg("answer_relevance")
    eval_run.avg_context_recall      = _avg("context_recall")
    eval_run.avg_hallucination_score = _avg("hallucination_score")
    eval_run.avg_overall             = _avg("overall")
    eval_run.hallucination_rate      = (
        sum(1 for s in ok if s["hallucination_score"] > HALLUCINATION_THRESHOLD) / len(ok) if ok else 0.0
    )
    return eval_run


def _dir(data_dir: str | Path | None) -> Path:
    return Path(data_dir) if data_dir is not None else evals_dir()


def save_eval_dict(payload: dict[str, Any], data_dir: str | Path | None = None) -> Path:
    """Persist an eval run dict (EvalRun.to_dict() shape)."""
    run_id = str(payload.get("run_id", ""))
    if not is_valid_run_id(run_id):
        raise ValueError(f"Invalid run_id {run_id!r}")
    out_dir = _dir(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{run_id}.json"
    out_file.write_text(json.dumps(payload, indent=2))
    return out_file


def save_eval_run(eval_run: EvalRun, data_dir: str | Path | None = None) -> Path:
    """Persist an EvalRun to disk (defaults to <AW_DATA_DIR>/evals)."""
    return save_eval_dict(eval_run.to_dict(), data_dir)


def load_eval_run(run_id: str, data_dir: str | Path | None = None) -> dict[str, Any] | None:
    if not is_valid_run_id(run_id):
        return None
    f = _dir(data_dir) / f"{run_id}.json"
    if not f.exists():
        return None
    return json.loads(f.read_text())


def load_eval_runs(data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Load all persisted EvalRun summaries (no per-sample details), newest first."""
    out_dir = _dir(data_dir)
    if not out_dir.exists():
        return []
    runs = []
    for f in out_dir.glob("*.json"):
        try:
            data = json.loads(f.read_text())
            runs.append({k: v for k, v in data.items() if k != "samples"})
        except (OSError, ValueError):
            pass
    return sorted(runs, key=lambda r: r.get("timestamp", ""), reverse=True)

"""
RAG evaluation harness — runs a test suite of (question, expected_answer)
pairs through an agent pipeline, scores each output with the LLM judge,
and persists an EvalRun record for comparison in the dashboard.

See examples/run_eval.py for a runnable end-to-end example.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.config import default_model, evals_dir, is_valid_run_id
from src.eval.judge import JudgeResult, score
from src.eval.metrics import average_metrics, compute_metrics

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
    avg_metrics: dict[str, float | None] = field(default_factory=dict)  # lexical metrics, 0-1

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
            "avg_metrics": self.avg_metrics,
            "samples": self.samples,
        }


def _run_sample(
    sample: EvalSample, pipeline_fn: Callable[[str], dict[str, str]], scorer: Scorer | None
) -> dict[str, Any]:
    """Run and score one sample; pipeline and scorer exceptions are recorded, not raised."""
    question = sample["question"]
    expected = sample.get("expected", "")
    pipeline_error = None
    started = time.perf_counter()
    try:
        out = pipeline_fn(question)
        latency_ms = (time.perf_counter() - started) * 1000
        answer = out.get("answer")
        answer = "" if answer is None else str(answer)
        context = str(out.get("context") or sample.get("context") or "")
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        answer, context, pipeline_error = "", "", str(exc) or type(exc).__name__

    metrics: dict[str, float | None] = {}
    if pipeline_error:
        scores = JudgeResult(error=f"pipeline failed: {pipeline_error}").to_dict()
    else:
        metrics = compute_metrics(answer, context, str(expected or ""))
        try:
            if scorer is None:
                scores = score(question, context, answer, expected=str(expected or "")).to_dict()
            else:
                scores = scorer(question, context, answer).to_dict()
        except Exception as exc:
            scores = JudgeResult(error=f"scorer failed: {str(exc) or type(exc).__name__}").to_dict()

    return {
        "question": question,
        "expected": expected,
        "answer": answer,
        "context": context,
        "context_snippet": context[:300],
        "pipeline_error": pipeline_error,
        "latency_ms": round(latency_ms, 2),  # pipeline only, scoring excluded
        "scores": scores,
        "metrics": metrics,
    }


def run_eval(
    test_set: list[EvalSample],
    pipeline_fn: Callable[[str], dict[str, str]],
    label: str = "eval",
    model: str | None = None,
    prompt_variant: str = "default",
    retrieval_strategy: str = "hybrid",
    scorer: Scorer | None = None,
    max_workers: int = 1,
) -> EvalRun:
    """
    Run an evaluation.

    Args:
        test_set: List of {"question": ..., "context": ..., "expected": ...} dicts.
                  context is a fallback when the pipeline returns none; expected
                  is used by the default judge and the lexical metrics.
        pipeline_fn: Callable that takes a question string and returns
                     {"answer": str, "context": str}.  Wrap your agent here.
        label: Human-readable name for this run (shown in dashboard).
        scorer: Override the LLM judge (defaults to src.eval.judge.score).
        max_workers: Samples to run at once; above 1, pipeline_fn and scorer must be thread-safe.
                     Sample order is always preserved.

    Returns:
        An EvalRun with per-sample JudgeResult scores and aggregate metrics.
    """
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")
    eval_run = EvalRun(
        label=label,
        model=model or default_model(),
        prompt_variant=prompt_variant,
        retrieval_strategy=retrieval_strategy,
    )

    if max_workers == 1:
        scored_samples = [_run_sample(s, pipeline_fn, scorer) for s in test_set]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            scored_samples = list(pool.map(lambda s: _run_sample(s, pipeline_fn, scorer), test_set))

    eval_run.samples = scored_samples
    ok = [s["scores"] for s in scored_samples if s["scores"].get("error") is None]
    eval_run.scored_count = len(ok)
    eval_run.avg_metrics = average_metrics([s["metrics"] for s in scored_samples])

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
    # Write beside the target, then swap, so readers never see a half-written file.
    tmp = out_dir / f".{run_id}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, out_file)
    finally:
        tmp.unlink(missing_ok=True)
    return out_file


def save_eval_run(eval_run: EvalRun, data_dir: str | Path | None = None) -> Path:
    """Persist an EvalRun to disk (defaults to <AW_DATA_DIR>/evals)."""
    return save_eval_dict(eval_run.to_dict(), data_dir)


def _read(path: Path) -> dict[str, Any] | None:
    """Parse a stored run; None if it is missing, corrupt or not shaped like an eval run."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or not is_valid_run_id(str(data.get("run_id", ""))):
        return None
    return data if isinstance(data.get("samples", []), list) else None


def load_eval_run(run_id: str, data_dir: str | Path | None = None) -> dict[str, Any] | None:
    """Load one run, or None if the id is invalid or the file is missing or corrupt."""
    if not is_valid_run_id(run_id):
        return None
    return _read(_dir(data_dir) / f"{run_id}.json")


def load_eval_runs(data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Load all persisted EvalRun summaries (no per-sample details), newest first; bad files are skipped."""
    out_dir = _dir(data_dir)
    if not out_dir.exists():
        return []
    runs = [data for f in out_dir.glob("*.json") if (data := _read(f)) is not None]
    summaries = [{k: v for k, v in data.items() if k != "samples"} for data in runs]
    return sorted(summaries, key=lambda r: str(r.get("timestamp") or ""), reverse=True)


def delete_eval_run(run_id: str, data_dir: str | Path | None = None) -> bool:
    """Delete a stored run. False if the id is invalid or nothing was stored."""
    if not is_valid_run_id(run_id):
        return False
    try:
        (_dir(data_dir) / f"{run_id}.json").unlink()
    except FileNotFoundError:
        return False
    return True

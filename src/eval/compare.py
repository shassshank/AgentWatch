"""Compare two saved eval runs and decide whether the candidate regressed."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

SCORE_METRICS = ("avg_overall", "avg_faithfulness", "avg_answer_relevance", "avg_context_recall")
# Lower is better for these.
HALLUCINATION_SCORE = "avg_hallucination_score"  # 0-10, limited by max_drop
HALLUCINATION_RATE = "hallucination_rate"        # 0-1, limited by max_hallucination_increase


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _samples(run: dict[str, Any]) -> list[dict[str, Any]]:
    samples = run.get("samples") or []
    return [s for s in samples if isinstance(s, dict)] if isinstance(samples, list) else []


def _overall(sample: dict[str, Any]) -> float | None:
    scores = sample.get("scores")
    if not isinstance(scores, dict) or scores.get("error") is not None:
        return None
    return _num(scores.get("overall"))


def _coverage(run: dict[str, Any]) -> tuple[int, int]:
    samples = _samples(run)
    scored, total = _num(run.get("scored_count")), _num(run.get("sample_count"))
    if scored is None:
        scored = sum(_overall(s) is not None for s in samples)
    return int(scored), int(len(samples) if total is None else total)


def compare_evals(
    baseline: dict,
    candidate: dict,
    max_drop: float = 0.5,
    max_hallucination_increase: float = 0.1,
) -> dict:
    """
    Compare two EvalRun.to_dict() payloads.

    Fails when a 0-10 average worsens by more than max_drop (avg_hallucination_score
    worsens upwards), hallucination_rate rises by more than max_hallucination_increase,
    a metric is missing from the candidate, or either run has no scored samples.
    Lower scored coverage and regressed samples are reported but do not fail by themselves.
    """
    for name, run in (("baseline", baseline), ("candidate", candidate)):
        if not isinstance(run, dict):
            raise ValueError(f"{name} is not an eval run object")

    reasons: list[str] = []
    passed = True
    base_scored, base_total = _coverage(baseline)
    cand_scored, cand_total = _coverage(candidate)
    for name, scored in (("baseline", base_scored), ("candidate", cand_scored)):
        if scored == 0:
            passed = False
            reasons.append(f"{name} has no scored samples")
    if cand_scored and base_total and cand_total and cand_scored / cand_total < base_scored / base_total:
        reasons.append(f"scored coverage fell from {base_scored}/{base_total} to {cand_scored}/{cand_total}")

    metrics = []
    for metric in (*SCORE_METRICS, HALLUCINATION_SCORE, HALLUCINATION_RATE):
        before, after = _num(baseline.get(metric)), _num(candidate.get(metric))
        if before is None:
            continue
        if after is None:
            passed = False
            reasons.append(f"{metric} is missing from the candidate")
            continue
        delta = round(after - before, 4)
        worsening = -delta if metric in SCORE_METRICS else delta
        limit = max_hallucination_increase if metric == HALLUCINATION_RATE else max_drop
        regressed = worsening > limit
        if regressed:
            passed = False
            reasons.append(f"{metric} went from {before:g} to {after:g} (allowed change {limit:g})")
        metrics.append({"metric": metric, "baseline": before, "candidate": after,
                        "delta": delta, "regressed": regressed})

    # Repeated questions pair up in order.
    by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in _samples(candidate):
        by_question[str(sample.get("question", ""))].append(sample)
    regressed_samples = []
    for sample in _samples(baseline):
        question = str(sample.get("question", ""))
        if not by_question[question]:
            continue
        before, after = _overall(sample), _overall(by_question[question].pop(0))
        if before is None or after is None:
            continue
        delta = round(after - before, 4)
        if -delta > max_drop:
            regressed_samples.append({"question": question, "baseline_overall": before,
                                      "candidate_overall": after, "delta": delta})
    regressed_samples.sort(key=lambda s: s["delta"])

    return {
        "baseline": {"run_id": baseline.get("run_id"), "label": baseline.get("label")},
        "candidate": {"run_id": candidate.get("run_id"), "label": candidate.get("label")},
        "metrics": metrics,
        "regressed_samples": regressed_samples,
        "passed": passed,
        "reasons": reasons,
    }

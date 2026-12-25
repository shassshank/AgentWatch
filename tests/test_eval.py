"""Judge parsing + eval harness. The LLM judge is stubbed, so no API key is needed."""
from __future__ import annotations

import json

import pytest

from src.eval.harness import load_eval_run, load_eval_runs, run_eval, save_eval_run
from src.eval.judge import SCORE_KEYS, JudgeResult, parse_judge_output, response_text


def _reply(**overrides):
    base = dict.fromkeys(SCORE_KEYS, 5)
    return json.dumps({**base, **overrides})


def test_parse_plain_json():
    r = parse_judge_output(_reply(faithfulness=8, overall=7, hallucinated_claims=[]))
    assert r.faithfulness == 8 and r.overall == 7 and r.error is None


def test_parse_fenced_json_with_prose():
    raw = f"Here is my evaluation:\n```json\n{_reply(faithfulness=6, hallucination_score=2)}\n```\nThanks!"
    r = parse_judge_output(raw)
    assert r.faithfulness == 6 and r.hallucination_score == 2


def test_parse_clamps_out_of_range_scores():
    r = parse_judge_output(_reply(faithfulness=14, overall=-3))
    assert (r.faithfulness, r.overall) == (10.0, 0.0)


def test_parse_without_json_raises():
    with pytest.raises(ValueError):
        parse_judge_output("I cannot score this.")


def test_response_text_flattens_content_blocks():
    assert response_text([{"type": "text", "text": "Hel"}, "lo", {"type": "image"}]) == "Hello"
    assert response_text("plain") == "plain"


def _scorer(scores: dict):
    def judge(question, context, answer):
        s = scores[question]
        return s if isinstance(s, JudgeResult) else JudgeResult(**s)
    return judge


def test_run_eval_aggregates_exclude_failed_samples():
    test_set = [{"question": "q1"}, {"question": "q2"}, {"question": "q3"}]
    scorer = _scorer({
        "q1": {"overall": 8, "hallucination_score": 1},
        "q2": {"overall": 4, "hallucination_score": 9},
        "q3": JudgeResult(error="quota exceeded"),
    })
    run = run_eval(test_set, lambda q: {"answer": f"a-{q}", "context": "ctx"}, scorer=scorer)
    assert run.scored_count == 2
    assert run.avg_overall == pytest.approx(6.0)        # failed q3 not counted as a 0
    assert run.hallucination_rate == pytest.approx(0.5)  # 1 of 2 scored samples


def test_run_eval_records_pipeline_errors_without_mutating_input():
    test_set = [{"question": "boom"}]

    def pipeline(q):
        raise RuntimeError("retriever down")

    run = run_eval(test_set, pipeline, scorer=_scorer({}))
    assert test_set == [{"question": "boom"}]
    assert run.samples[0]["pipeline_error"] == "retriever down"
    assert run.samples[0]["scores"]["error"].startswith("pipeline failed")
    assert run.scored_count == 0 and run.avg_overall == 0.0


def test_save_and_load_eval_run_uses_aw_data_dir(isolated_data_dir):
    run = run_eval([{"question": "q1"}], lambda q: {"answer": "a", "context": "c"},
                   scorer=_scorer({"q1": {"overall": 9}}), label="demo")
    path = save_eval_run(run)
    assert path.parent == isolated_data_dir / "evals"
    [summary] = load_eval_runs()
    assert summary["label"] == "demo" and "samples" not in summary
    assert load_eval_run(run.run_id)["samples"][0]["answer"] == "a"
    assert load_eval_run("../nope") is None

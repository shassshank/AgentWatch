"""
CI gate: compare two eval result files.

    python -m src.eval.gate BASELINE.json CANDIDATE.json [--max-drop 0.5]

Exit codes: 0 passed, 1 regression, 2 bad input.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.eval.compare import SCORE_METRICS, compare_evals


def _load(path: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not any(m in data for m in SCORE_METRICS):
        raise ValueError("not an eval run (expected an object with avg_* scores)")
    return data


def format_report(result: dict) -> str:
    lines = [f"{'metric':<26}{'baseline':>10}{'candidate':>11}{'delta':>9}  status"]
    for m in result["metrics"]:
        lines.append(f"{m['metric']:<26}{m['baseline']:>10.3f}{m['candidate']:>11.3f}{m['delta']:>+9.3f}  "
                     + ("REGRESSED" if m["regressed"] else "ok"))
    if result["regressed_samples"]:
        lines += ["", "Regressed samples:"]
        lines += [f"  {s['delta']:+.2f}  {s['question']}" for s in result["regressed_samples"]]
    if result["reasons"]:
        lines += ["", "Notes:"] + [f"  - {r}" for r in result["reasons"]]
    return "\n".join([*lines, "", "PASSED" if result["passed"] else "FAILED"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.eval.gate", description="Fail when an eval run regressed.")
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--max-drop", type=float, default=0.5, help="allowed worsening of 0-10 averages")
    parser.add_argument("--max-hallucination-increase", type=float, default=0.1,
                        help="allowed rise of hallucination_rate (0-1)")
    args = parser.parse_args(argv)
    runs = []
    for path in (args.baseline, args.candidate):
        try:
            runs.append(_load(path))
        except (OSError, ValueError) as exc:
            print(f"error: {path}: {exc}", file=sys.stderr)
            return 2
    result = compare_evals(*runs, max_drop=args.max_drop,
                           max_hallucination_increase=args.max_hallucination_increase)
    print(format_report(result))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""
AgentWatch FastAPI server.

Endpoints:
  GET  /health                    — liveness check
  GET  /runs                      — list recent traced runs
  POST /runs                      — ingest a run record sent by an agent process (export_runs)
  GET  /runs/{run_id}             — get full run detail
  POST /runs/flush                — save spans captured inside *this* API process
  DELETE /runs/{run_id}           — delete a run
  GET  /evals                     — list eval runs
  POST /evals                     — ingest an eval run (examples/run_eval.py)
  GET  /evals/{run_id}            — get eval run detail
  POST /eval/score                — score a single (q, context, answer) triple
"""
from __future__ import annotations

from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from src.config import cors_origins, is_valid_run_id
from src.eval.harness import load_eval_run, load_eval_runs, save_eval_dict
from src.eval.judge import score as judge_score
from src.storage.run_store import delete_run, list_runs, load_run, save_run, save_run_dict
from src.tracing.span_processor import group_spans_by_run, spans_to_run_record
from src.tracing.tracer import clear_spans, get_finished_spans

load_dotenv()  # pick up GOOGLE_API_KEY etc. from .env when started with plain uvicorn

app = FastAPI(
    title="AgentWatch",
    description="LLM Agent Observability & RAG Evaluation Platform",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


def _require_valid_id(run_id: str) -> None:
    if not is_valid_run_id(run_id):
        raise HTTPException(status_code=400, detail=f"Invalid run_id {run_id!r}")


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health() -> dict:
    return {"status": "healthy", "service": "agentwatch"}


# ── Runs ──────────────────────────────────────────────────────────────────────
class RunIn(BaseModel):
    """A RunRecord.to_dict() payload. Extra fields are kept as-is."""
    model_config = ConfigDict(extra="allow")

    run_id: str
    nodes: list[dict[str, Any]] = Field(default_factory=list)
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_duration_ms: float = 0.0
    status: str = "ok"
    model: str = ""


@app.get("/runs")
def get_runs(limit: int = 100) -> list[dict]:
    return list_runs(limit=limit)


@app.post("/runs", status_code=201)
def ingest_run(run: RunIn) -> dict:
    _require_valid_id(run.run_id)
    save_run_dict(run.model_dump())
    return {"saved": run.run_id}


@app.post("/runs/flush")
def flush_spans() -> dict:
    """
    Drain the in-memory OTel exporter of *this* process, group spans by run_id,
    build RunRecord objects, persist them, and return a summary.

    Agents running in their own process should call
    src.tracing.exporter.export_runs() instead, which posts to POST /runs.
    """
    spans = get_finished_spans()
    if not spans:
        return {"message": "No spans to flush", "runs_saved": 0}

    groups = group_spans_by_run(spans)
    saved = []
    for run_id, run_spans in groups.items():
        record = spans_to_run_record(list(run_spans))
        if record and is_valid_run_id(record.run_id):
            save_run(record)
            saved.append(run_id)

    clear_spans()
    return {"message": f"Flushed {len(spans)} spans into {len(saved)} runs", "runs_saved": len(saved)}


@app.get("/runs/{run_id}")
def get_run(run_id: str) -> dict:
    _require_valid_id(run_id)
    record = load_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
    return record


@app.delete("/runs/{run_id}")
def remove_run(run_id: str) -> dict:
    _require_valid_id(run_id)
    if not delete_run(run_id):
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
    return {"deleted": run_id}


# ── Evals ─────────────────────────────────────────────────────────────────────
class EvalIn(BaseModel):
    """An EvalRun.to_dict() payload. Extra fields are kept as-is."""
    model_config = ConfigDict(extra="allow")

    run_id: str
    label: str = "eval"
    samples: list[dict[str, Any]] = Field(default_factory=list)


@app.get("/evals")
def get_evals() -> list[dict]:
    return load_eval_runs()


@app.post("/evals", status_code=201)
def ingest_eval(run: EvalIn) -> dict:
    _require_valid_id(run.run_id)
    save_eval_dict(run.model_dump())
    return {"saved": run.run_id}


@app.get("/evals/{run_id}")
def get_eval(run_id: str) -> dict:
    _require_valid_id(run_id)
    data = load_eval_run(run_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Eval run {run_id!r} not found")
    return data


# ── Score endpoint ─────────────────────────────────────────────────────────────
class ScoreRequest(BaseModel):
    question: str
    context: str
    answer: str


@app.post("/eval/score")
def score_single(req: ScoreRequest) -> dict:
    result = judge_score(req.question, req.context, req.answer)
    return result.to_dict()

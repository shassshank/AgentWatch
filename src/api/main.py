"""
AgentWatch FastAPI server.

Endpoints:
  GET  /health                    — liveness check
  GET  /runs                      — list recent traced runs
  POST /runs                      — ingest a run record sent by an agent process (export_runs)
  GET  /runs/{run_id}             — get full run detail
  POST /runs/flush                — save spans captured inside *this* API process
  DELETE /runs/{run_id}           — delete a run
  GET  /runs/{run_id}/diagnosis   — rule-based health check of one run
  GET  /stats                     — totals, error rate, latency percentiles, cost by model and day
  GET  /evals                     — list eval runs
  POST /evals                     — ingest an eval run (examples/run_eval.py)
  GET  /evals/compare             — regression check: ?baseline=ID&candidate=ID
  GET  /evals/{run_id}            — get eval run detail
  DELETE /evals/{run_id}          — delete an eval run
  POST /eval/score                — score a single (q, context, answer) triple

If AW_API_KEY is set, every endpoint except /health requires it in the X-API-Key header.
"""
from __future__ import annotations

import secrets
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from src.agents.diagnoser import diagnose_run
from src.config import api_key, cors_origins, is_valid_run_id
from src.eval.compare import compare_evals
from src.eval.harness import delete_eval_run, load_eval_run, load_eval_runs, save_eval_dict
from src.eval.judge import score as judge_score
from src.stats import summarize_runs
from src.storage.run_store import MANIFEST_LIMIT, delete_run, list_runs, load_run, save_run, save_run_dict
from src.tracing.span_processor import group_spans_by_run, spans_to_run_record
from src.tracing.tracer import get_finished_spans, remove_spans

load_dotenv()  # pick up GOOGLE_API_KEY etc. from .env when started with plain uvicorn


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = api_key()
    if expected and not secrets.compare_digest((x_api_key or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header")


app = FastAPI(
    title="AgentWatch",
    description="LLM Agent Observability & RAG Evaluation Platform",
    version="1.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key"],
)


AUTH = [Depends(require_api_key)]


def _payload(model: BaseModel) -> dict[str, Any]:
    """Dump a request body, dropping a null timestamp so the store fills it in."""
    data = model.model_dump()
    if data.get("timestamp") is None:
        data.pop("timestamp", None)
    return data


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
    timestamp: str | None = None
    total_tokens: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    total_duration_ms: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    status: str = "ok"
    model: str = ""


@app.get("/runs", dependencies=AUTH)
def get_runs(limit: int = Query(default=100, ge=1, le=MANIFEST_LIMIT)) -> list[dict]:
    return list_runs(limit=limit)


@app.post("/runs", status_code=201, dependencies=AUTH)
def ingest_run(run: RunIn) -> dict:
    _require_valid_id(run.run_id)
    save_run_dict(_payload(run))
    return {"saved": run.run_id}


@app.post("/runs/flush", dependencies=AUTH)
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

    remove_spans(spans)  # keep spans that finished while we were saving
    return {"message": f"Flushed {len(spans)} spans into {len(saved)} runs", "runs_saved": len(saved)}


@app.get("/runs/{run_id}", dependencies=AUTH)
def get_run(run_id: str) -> dict:
    _require_valid_id(run_id)
    record = load_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
    return record


@app.delete("/runs/{run_id}", dependencies=AUTH)
def remove_run(run_id: str) -> dict:
    _require_valid_id(run_id)
    if not delete_run(run_id):
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
    return {"deleted": run_id}


@app.get("/runs/{run_id}/diagnosis", dependencies=AUTH)
def get_diagnosis(run_id: str) -> dict:
    """Deterministic checks only: opening a run never triggers an LLM call."""
    return diagnose_run(get_run(run_id), history=list_runs(limit=100))


@app.get("/stats", dependencies=AUTH)
def get_stats() -> dict:
    """Aggregates over the runs in the manifest (the newest 500)."""
    return summarize_runs(list_runs(limit=MANIFEST_LIMIT))


# ── Evals ─────────────────────────────────────────────────────────────────────
class EvalIn(BaseModel):
    """An EvalRun.to_dict() payload. Extra fields are kept as-is."""
    model_config = ConfigDict(extra="allow")

    run_id: str
    label: str = "eval"
    timestamp: str | None = None
    samples: list[dict[str, Any]] = Field(default_factory=list)


@app.get("/evals", dependencies=AUTH)
def get_evals() -> list[dict]:
    return load_eval_runs()


@app.post("/evals", status_code=201, dependencies=AUTH)
def ingest_eval(run: EvalIn) -> dict:
    _require_valid_id(run.run_id)
    save_eval_dict(_payload(run))
    return {"saved": run.run_id}


# Declared before /evals/{run_id} so "compare" is not read as an ID.
@app.get("/evals/compare", dependencies=AUTH)
def compare(baseline: str, candidate: str) -> dict:
    return compare_evals(get_eval(baseline), get_eval(candidate))


@app.delete("/evals/{run_id}", dependencies=AUTH)
def remove_eval(run_id: str) -> dict:
    _require_valid_id(run_id)
    if not delete_eval_run(run_id):
        raise HTTPException(status_code=404, detail=f"Eval run {run_id!r} not found")
    return {"deleted": run_id}


@app.get("/evals/{run_id}", dependencies=AUTH)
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


@app.post("/eval/score", dependencies=AUTH)
def score_single(req: ScoreRequest) -> dict:
    result = judge_score(req.question, req.context, req.answer)
    return result.to_dict()

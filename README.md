<div align="center">

# 🔭 AgentWatch

**Observability and RAG evaluation for LangGraph agents.**
See what every agent step costs, how long it takes and what it called, then grade the answers with an LLM judge.

<!-- [TODO] Add a CI workflow (e.g. .github/workflows/ci.yml running pytest), then replace the static Tests badge with:
[![Build](https://github.com/shassshank/AgentWatch/actions/workflows/ci.yml/badge.svg)](https://github.com/shassshank/AgentWatch/actions/workflows/ci.yml) -->
[![Tests](https://img.shields.io/badge/tests-38%20passing-brightgreen?style=flat)](#running-tests)
[![Coverage](https://img.shields.io/badge/coverage-90%25-brightgreen?style=flat)](#running-tests)
[![Version](https://img.shields.io/badge/version-1.1.0-blue?style=flat)](#)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg?style=flat)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)

[![OpenTelemetry](https://img.shields.io/badge/OpenTelemetry-traces-000000?style=flat&logo=opentelemetry)](https://opentelemetry.io)
[![LangGraph](https://img.shields.io/badge/LangGraph-agents-FF6B35?style=flat)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?style=flat&logo=streamlit)](https://streamlit.io)
[![Gemini](https://img.shields.io/badge/Gemini-free%20tier-4285F4?style=flat&logo=google)](https://aistudio.google.com)

</div>

<p align="center">
  <img src="assets/hero.png" width="100%" alt="AgentWatch traces a 3-node LangGraph run (RetrieverAgent, GeneratorAgent, VerifierAgent) with per-node latency, tokens and USD cost, where GeneratorAgent accounts for all 508 tokens and $0.000364; an LLM judge scores the answer on 5 dimensions from 0 to 10 and flags a hallucinated claim that contradicts the retrieved context.">
</p>

<!-- [TODO] Add a dashboard screenshot or GIF here, e.g. docs/dashboard.png -->

## Table of contents

- [Why AgentWatch](#why-agentwatch)
- [Features](#features)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Configuration](#configuration)
- [API reference](#api-reference)
- [Running tests](#running-tests)
- [Tech stack](#tech-stack)
- [Contributing](#contributing)
- [License](#license)

## Why AgentWatch

A multi-agent LangGraph system can mostly work and still leave you guessing:

- Which agent uses most of the tokens on a five-step run?
- When an answer is wrong, did retrieval fail or did generation fail?
- Does the new prompt actually score better than the old one?
- Which answers contain claims that aren't in the source documents?

AgentWatch wraps each LangGraph node in an OpenTelemetry span, turns the spans into per-run records with token counts, tool calls, latency and dollar cost, and shows them in a Streamlit dashboard. A Gemini-based judge scores RAG answers on five dimensions and flags hallucinated claims, so you can compare prompt variants side by side.

## Features

| | |
|---|---|
| 🛰️ **Per-node tracing**<br>One `with agent_span(...)` block per node records tokens, latency, tool calls, state transitions and errors. | 💰 **Cost per request**<br>USD cost per node and per run, from token counts and a pricing table you can override with an env var. |
| ⚖️ **LLM-as-judge scoring**<br>Faithfulness, answer relevance, context recall, hallucination and overall, each 0 to 10, at temperature 0. | 🚨 **Hallucination monitor**<br>Lists answers with a hallucination score above 5, together with the specific claims the judge flagged. |
| 🧪 **Experiment comparison**<br>Run the same test set with different prompts or retrieval strategies and compare the averages in one chart. | 📦 **Small footprint**<br>Plain JSON files on disk, no database. Agents export runs with the standard library only. |
| 🔁 **Works across processes**<br>`export_runs()` sends runs from your agent's process to the API, and saves them locally if the API is down. | 🐳 **Docker ready**<br>`docker compose up` starts the API and dashboard with a shared data volume and a health check. |

## Architecture

```mermaid
flowchart LR
    subgraph agent["Your agent process"]
        N1["retriever node"] --> N2["generator node"] --> N3["verifier node"]
        N1 & N2 & N3 -. "agent_span()" .-> MEM[("In-memory<br>OTel spans")]
        MEM -- "export_runs()" --> EXP["RunRecord<br>tokens, cost, latency"]
    end

    subgraph evals["Eval script"]
        TS["Test set"] --> PIPE["Your pipeline"] --> JUDGE["Gemini judge<br>5 scores + claims"]
    end

    EXP -- "POST /runs" --> API["FastAPI<br>:8000"]
    JUDGE -- "POST /evals" --> API
    API --> DISK[("data/runs<br>data/evals")]
    EXP -. "fallback if API is down" .-> DISK
    DASH["Streamlit dashboard<br>:8501"] -- "GET /runs, /evals" --> API
```

### Project layout

```
AgentWatch/
├── app/
│   └── dashboard.py          # Streamlit: Live Traces, RAG Eval, Hallucination tabs
├── assets/
│   └── hero.png              # README hero image
├── data/                     # Created at runtime (AW_DATA_DIR)
│   ├── runs/                 # One JSON file per traced run + _manifest.json
│   └── evals/                # One JSON file per eval run
├── examples/
│   ├── hello_trace.py        # Sample trace, no API key needed
│   ├── example_agent.py      # 3-node LangGraph agent with tracing
│   └── run_eval.py           # Compares two prompt variants with the judge
├── src/
│   ├── config.py             # Env settings: data dir, model, API base, CORS
│   ├── client.py             # Stdlib JSON client for the API
│   ├── tracing/
│   │   ├── tracer.py         # OTel setup and agent_span()
│   │   ├── span_processor.py # Spans to RunRecord, cost calculation
│   │   └── exporter.py       # export_runs(): send runs to the API
│   ├── eval/
│   │   ├── judge.py          # LLM-as-judge scoring
│   │   └── harness.py        # run_eval() and EvalRun storage
│   ├── storage/
│   │   └── run_store.py      # JSON run store with manifest index
│   └── api/
│       └── main.py           # FastAPI app
├── tests/                    # 38 tests, no API key needed
├── run.py                    # Starts the API and dashboard together
├── docker-compose.yml
├── Dockerfile.api
├── Dockerfile.dashboard
└── requirements.txt
```

## Quick start

Get the code, then pick **one** of the two options below. Both give you the same thing: the API on http://localhost:8000 and the dashboard on http://localhost:8501. No API key is needed to try it.

```bash
git clone https://github.com/shassshank/AgentWatch.git
cd AgentWatch
cp .env.example .env             # Windows: copy .env.example .env
```

### Option A: run with Python

Requires Python 3.11+. Run the commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py --demo
```

`run.py` starts the API and the dashboard, sends one sample trace and opens the dashboard in your browser. The sample run `hello-agentwatch` is under **Live Traces**. Press `Ctrl+C` to stop. Leave out `--demo` to start without sample data.

### Option B: run with Docker

Requires Docker. Nothing else is installed on your machine.

```bash
docker compose up --build
```

Then, in a second terminal, send the sample trace and open http://localhost:8501:

```bash
docker compose exec api python examples/hello_trace.py
```

Press `Ctrl+C` in the first terminal to stop. Runs and evals are kept in `./data`, so they survive restarts.

### Next: try it with Gemini (optional, either option)

Add a free key from [Google AI Studio](https://aistudio.google.com) to `.env` as `GOOGLE_API_KEY=...`, restart (Option A: `python run.py`, Option B: `docker compose up`), and run the examples:

| | Option A: Python | Option B: Docker |
|---|---|---|
| Trace a real 3-node LangGraph run (Live Traces) | `python examples/example_agent.py` | `docker compose exec api python examples/example_agent.py` |
| Score two prompt variants (RAG Eval, Hallucination) | `python examples/run_eval.py` | `docker compose exec api python examples/run_eval.py` |

## Usage

### Trace a LangGraph node

```python
from src.tracing.tracer import setup_tracer, agent_span
from src.tracing.exporter import export_runs

setup_tracer()  # once at startup

def generator_node(state):
    with agent_span("generator_node", agent_name="GeneratorAgent", run_id=state["run_id"]) as span:
        span.set_attribute("model", "gemini-2.5-flash")
        response = llm.invoke(messages)
        span.set_attribute("llm.input_tokens", response.usage_metadata["input_tokens"])
        span.set_attribute("llm.output_tokens", response.usage_metadata["output_tokens"])
        span.add_event("tool_call", {"tool": "vector_search", "k": 5})
        span.add_event("state_transition", {"transition": "generator -> verifier"})
    return {**state, "answer": response.content}

# after graph.invoke(...) finishes:
export_runs()   # POST /runs, or save to AW_DATA_DIR if the API is unreachable
```

| Span data | Recorded as |
|---|---|
| Agent and run | `agent.name`, `run.id` (all spans with the same `run.id` form one run) |
| Tokens | `llm.input_tokens`, `llm.output_tokens`, `llm.total_tokens` |
| Model for cost | `model` |
| Latency | `duration_ms` (set automatically) |
| Tool calls | `tool_call` events |
| DAG edges | `state_transition` events |
| Errors | span status and exception, set automatically when the block raises |

### Evaluate a RAG pipeline

```python
from src.client import post_json
from src.eval.harness import run_eval

test_set = [
    {"question": "How long must token logs be kept?", "expected": "At least 90 days."},
]

def pipeline(question: str) -> dict:
    context = my_retriever(question)
    answer = my_generator(question, context)
    return {"answer": answer, "context": context}

eval_run = run_eval(test_set, pipeline, label="hybrid-v2", prompt_variant="strict")
print(eval_run.avg_overall, eval_run.hallucination_rate)
post_json("/evals", eval_run.to_dict())   # shows up in the dashboard
```

`examples/run_eval.py` is a complete, runnable version of this.

## Configuration

Set these in `.env` (see `.env.example`).

| Variable | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | none | Gemini key for the examples and the judge |
| `AW_MODEL` | `gemini-2.5-flash` | Model for the examples and for cost estimates |
| `AW_JUDGE_MODEL` | value of `AW_MODEL` | Model used by the judge |
| `AW_PRICING_JSON` | built-in table | Override prices, e.g. `{"my-model": {"input": 0.0003, "output": 0.0025}}` (USD per 1k tokens) |
| `AW_DATA_DIR` | `data` | Root folder; runs go to `runs/`, evals to `evals/` |
| `AW_API_BASE` | `http://localhost:8000` | Where agents and the dashboard reach the API |
| `AW_CORS_ORIGINS` | `http://localhost:8501` | Comma-separated browser origins allowed to call the API |
| `AW_CONSOLE_SPANS` | `0` | Set to `1` to also print spans to the console |

Model prices change often. Check the [Gemini pricing page](https://ai.google.dev/gemini-api/docs/pricing) and override entries with `AW_PRICING_JSON` instead of editing code.

## API reference

Interactive docs are at `http://localhost:8000/docs` while the API is running.

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `GET` | `/runs?limit=100` | Recent run summaries from the manifest |
| `POST` | `/runs` | Store a run record (used by `export_runs()`) |
| `GET` | `/runs/{run_id}` | Full run with per-node breakdown |
| `DELETE` | `/runs/{run_id}` | Delete a run |
| `POST` | `/runs/flush` | Save spans captured inside the API process itself |
| `GET` | `/evals` | Eval run summaries, newest first |
| `POST` | `/evals` | Store an eval run (used by `examples/run_eval.py`) |
| `GET` | `/evals/{run_id}` | One eval run with per-sample scores |
| `POST` | `/eval/score` | Score a single question, context and answer |

Run IDs may contain letters, digits, `-`, `_` and `.`, up to 128 characters. Other IDs get a `400`.

Example scoring request:

```bash
curl -X POST http://localhost:8000/eval/score \
  -H "Content-Type: application/json" \
  -d '{"question": "What must agents log?",
       "context": "Article 4.2: Every AI agent must log input and output token counts.",
       "answer": "Agents must log input and output token counts for each model call."}'
```

```json
{
  "faithfulness": 9.0,
  "answer_relevance": 9.0,
  "context_recall": 8.0,
  "hallucination_score": 0.0,
  "overall": 9.0,
  "reasoning": "...",
  "hallucinated_claims": [],
  "error": null
}
```

## Running tests

The tests need no API key and make no network calls to Gemini.

```bash
pytest tests/ -v

# with coverage
pip install pytest-cov
pytest tests/ --cov=src --cov-report=term-missing
```

## Tech stack

| Part | Technology |
|---|---|
| Tracing | OpenTelemetry SDK |
| Agents | LangGraph, LangChain |
| LLM and judge | Google Gemini API |
| API | FastAPI, Pydantic, Uvicorn |
| Dashboard | Streamlit, pandas |
| Storage | JSON files with a manifest index |
| Deployment | Docker Compose |

## Contributing

Contributions are welcome, from typo fixes to new features.

1. Fork the repository and create a branch: `git checkout -b feature/my-change`
2. Make your change and add or update tests in `tests/`.
3. Run `pytest tests/` and make sure everything passes.
4. Open a pull request that explains what changed and why.

For larger changes, please open an issue first so we can agree on the approach. Bug reports with steps to reproduce are just as useful as code.

## License

AgentWatch is released under the [MIT License](LICENSE). Copyright (c) 2026 Shashank Patil.

<div align="center">

Built by <a href="https://github.com/shassshank">Shashank Patil</a>

</div>

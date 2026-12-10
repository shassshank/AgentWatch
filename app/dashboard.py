"""
AgentWatch — Streamlit Dashboard

Tabs:
  1. Live Traces    — per-run token usage, cost, latency, tool call graph
  2. RAG Eval       — multi-run experiment comparison across prompt variants
  3. Hallucination  — samples flagged by LLM-as-judge with score breakdown
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import requests
import streamlit as st
import pandas as pd

# Allow running from project root: streamlit run app/dashboard.py
sys.path.insert(0, str(Path(__file__).parent.parent))

API_BASE = os.environ.get("AW_API_BASE", "http://localhost:8000")

st.set_page_config(
    page_title="AgentWatch",
    page_icon="🔭",
    layout="wide",
)

# ── Helpers ────────────────────────────────────────────────────────────────────
def api(path: str, method: str = "GET", **kwargs):
    try:
        resp = requests.request(method, f"{API_BASE}{path}", timeout=10, **kwargs)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        return {"error": str(exc)}


def color_score(val: float) -> str:
    if val >= 8:
        return "background-color: #c6efce; color: #276221"
    elif val >= 5:
        return "background-color: #ffeb9c; color: #9c5700"
    else:
        return "background-color: #ffc7ce; color: #9c0006"


# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🔭 AgentWatch")
st.caption("LLM Agent Observability & RAG Evaluation Platform")

tab1, tab2, tab3 = st.tabs(["📊 Live Traces", "🧪 RAG Eval", "🚨 Hallucination"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — LIVE TRACES
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    if st.button("🔄 Refresh runs"):
        st.rerun()

    runs_data = api("/runs?limit=100")
    if "error" in runs_data:
        st.error(f"Could not reach API: {runs_data['error']}")
        st.info("Start the API with: `uvicorn src.api.main:app --reload`")
    elif not runs_data:
        st.info("No runs yet. Wrap your agent's steps in `agent_span()` and call `export_runs()` "
                "when the run finishes — or try `python examples/example_agent.py`.")
    else:
        df = pd.DataFrame(runs_data)
        # ── Summary table ──────────────────────────────────────────────────
        st.subheader(f"Recent Runs ({len(df)})")
        display_cols = [c for c in ["run_id", "timestamp", "model", "total_tokens",
                                    "total_cost_usd", "total_duration_ms",
                                    "node_count", "status"] if c in df.columns]
        st.dataframe(df[display_cols], use_container_width=True)

        # ── Run detail ─────────────────────────────────────────────────────
        st.subheader("Run Detail")
        run_ids = df["run_id"].tolist() if "run_id" in df.columns else []
        selected = st.selectbox("Select a run", run_ids)
        if selected:
            detail = api(f"/runs/{selected}")
            if "error" in detail:
                st.error(detail["error"])
            else:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Tokens",   detail.get("total_tokens", 0))
                c2.metric("Cost (USD)",     f"${detail.get('total_cost_usd', 0):.6f}")
                c3.metric("Duration (ms)",  f"{detail.get('total_duration_ms', 0):.1f}")
                c4.metric("Status",         detail.get("status", "—"))

                nodes = detail.get("nodes", [])
                if nodes:
                    st.markdown("**Per-Node Breakdown**")
                    node_df = pd.DataFrame([{
                        "Agent":        n.get("agent_name"),
                        "Span":         n.get("span_name"),
                        "Duration ms":  n.get("duration_ms"),
                        "Input Tokens": n.get("input_tokens"),
                        "Output Tokens":n.get("output_tokens"),
                        "Cost USD":     f"${n.get('cost_usd', 0):.6f}",
                        "Tool Calls":   len(n.get("tool_calls", [])),
                        "Error":        n.get("error") or "",
                    } for n in nodes])
                    st.dataframe(node_df, use_container_width=True)

                    # Tool call graph
                    all_tools = [tc for n in nodes for tc in n.get("tool_calls", [])]
                    if all_tools:
                        st.markdown("**Tool Calls**")
                        st.json(all_tools)

                    # State transitions
                    all_transitions = [t for n in nodes for t in n.get("state_transitions", [])]
                    if all_transitions:
                        st.markdown("**State Transitions**")
                        for t in all_transitions:
                            st.code(t)

                # Delete button
                if st.button(f"🗑 Delete run {selected[:8]}…"):
                    api(f"/runs/{selected}", method="DELETE")
                    st.success("Run deleted")
                    st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — RAG EVAL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("RAG Evaluation Runs")
    if st.button("🔄 Refresh evals"):
        st.rerun()

    evals = api("/evals")
    if "error" in evals:
        st.error(f"Could not reach API: {evals['error']}")
    elif not evals:
        st.info("No eval runs yet. Try `python examples/run_eval.py`, or call "
                "`src.eval.harness.run_eval()` and send the result to `POST /evals`.")
    else:
        eval_df = pd.DataFrame(evals)
        score_cols = ["avg_faithfulness", "avg_answer_relevance",
                      "avg_context_recall", "avg_overall"]
        display_cols = [c for c in
            ["label", "model", "prompt_variant", "retrieval_strategy",
             "timestamp", "sample_count"] + score_cols + ["avg_hallucination_score", "hallucination_rate"]
            if c in eval_df.columns]
        st.dataframe(eval_df[display_cols], use_container_width=True)

        # Bar chart comparison
        if len(evals) > 1 and all(c in eval_df.columns for c in score_cols):
            st.subheader("Score Comparison")
            chart_df = eval_df[["label"] + score_cols].set_index("label")
            st.bar_chart(chart_df)

        # Detail view
        st.subheader("Eval Run Detail")
        eval_ids = eval_df["run_id"].tolist() if "run_id" in eval_df.columns else []
        sel_eval = st.selectbox("Select eval run", eval_ids)
        if sel_eval:
            detail = api(f"/evals/{sel_eval}")
            if "error" in detail:
                st.error(detail["error"])
            else:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Avg Overall",    f"{detail.get('avg_overall', 0):.1f}/10")
                c2.metric("Faithfulness",   f"{detail.get('avg_faithfulness', 0):.1f}/10")
                c3.metric("Hallucination ↓", f"{detail.get('avg_hallucination_score', 0):.1f}/10")
                c4.metric("Halluc. Rate",   f"{detail.get('hallucination_rate', 0)*100:.0f}%")

                samples = detail.get("samples", [])
                if samples:
                    st.markdown("**Per-Sample Scores**")
                    sample_rows = []
                    for s in samples:
                        row = {"Question": s.get("question", "")[:80]}
                        scores = s.get("scores", {})
                        row.update({
                            "Faithfulness":    scores.get("faithfulness", 0),
                            "Relevance":       scores.get("answer_relevance", 0),
                            "Recall":          scores.get("context_recall", 0),
                            "Hallucination":   scores.get("hallucination_score", 0),
                            "Overall":         scores.get("overall", 0),
                        })
                        sample_rows.append(row)
                    st.dataframe(pd.DataFrame(sample_rows), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — HALLUCINATION MONITOR
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Hallucination Monitor")
    st.caption("Samples where LLM-as-judge flagged hallucination_score > 5")

    # Load all eval runs and extract flagged samples
    evals_all = api("/evals")
    if "error" in evals_all:
        st.error(evals_all["error"])
    elif not evals_all:
        st.info("No eval runs yet. Run `python examples/run_eval.py` to score some answers.")
    else:
        flagged = []
        for e_summary in evals_all:
            rid = e_summary.get("run_id")
            if not rid:
                continue
            detail = api(f"/evals/{rid}")
            if "error" in detail:
                continue
            for s in detail.get("samples", []):
                h_score = s.get("scores", {}).get("hallucination_score", 0)
                if h_score > 5:
                    flagged.append({
                        "Eval Run":       e_summary.get("label", rid[:8]),
                        "Question":       s.get("question", "")[:80],
                        "Answer snippet": s.get("answer", "")[:120],
                        "Halluc. Score":  h_score,
                        "Overall":        s.get("scores", {}).get("overall", 0),
                        "Claims":         ", ".join(s.get("scores", {}).get("hallucinated_claims", [])),
                    })

        if not flagged:
            st.success("✅ No hallucinations flagged (score > 5) across all eval runs.")
        else:
            st.warning(f"⚠️ {len(flagged)} sample(s) flagged for potential hallucination")
            st.dataframe(pd.DataFrame(flagged), use_container_width=True)

        # Manual score tool
        st.subheader("Score a Single Response")
        with st.form("score_form"):
            q = st.text_area("Question")
            c = st.text_area("Context (retrieved chunks)")
            a = st.text_area("Answer (LLM output)")
            submitted = st.form_submit_button("Score with LLM judge")
            if submitted and q and c and a:
                result = api("/eval/score", method="POST",
                             json={"question": q, "context": c, "answer": a})
                if "error" in result:
                    st.error(result["error"])
                else:
                    cols = st.columns(5)
                    cols[0].metric("Faithfulness",    f"{result.get('faithfulness', 0):.1f}")
                    cols[1].metric("Relevance",       f"{result.get('answer_relevance', 0):.1f}")
                    cols[2].metric("Recall",          f"{result.get('context_recall', 0):.1f}")
                    cols[3].metric("Hallucination ↓", f"{result.get('hallucination_score', 0):.1f}")
                    cols[4].metric("Overall",         f"{result.get('overall', 0):.1f}")
                    if result.get("reasoning"):
                        st.markdown(f"**Reasoning:** {result['reasoning']}")
                    if result.get("hallucinated_claims"):
                        st.warning("Hallucinated claims: " + ", ".join(result["hallucinated_claims"]))

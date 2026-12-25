"""
AgentWatch — Streamlit Dashboard

Tabs:
  1. Live Traces    — per-run token usage, cost, latency, tool call graph
  2. RAG Eval       — multi-run experiment comparison across prompt variants
  3. Hallucination  — samples flagged by LLM-as-judge with score breakdown
"""
from __future__ import annotations

import html
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# Allow running from project root: streamlit run app/dashboard.py
sys.path.insert(0, str(Path(__file__).parent.parent))

API_BASE = os.environ.get("AW_API_BASE", "http://localhost:8000")

st.set_page_config(
    page_title="AgentWatch",
    page_icon="🔭",
    layout="wide",
)


# ── Helpers ────────────────────────────────────────────────────────────────────
def api(path: str, method: str = "GET", **kwargs: Any) -> tuple[Any, str | None]:
    """Call the AgentWatch API and return (data, error_message)."""
    api_key = os.environ.get("AW_API_KEY")
    if api_key:
        headers = dict(kwargs.pop("headers", {}) or {})
        headers.setdefault("X-API-Key", api_key)
        kwargs["headers"] = headers

    try:
        resp = requests.request(method, f"{API_BASE}{path}", timeout=10, **kwargs)
        resp.raise_for_status()
        if resp.status_code == 204 or not resp.content:
            return None, None
        return resp.json(), None
    except requests.HTTPError as exc:
        detail = ""
        if exc.response is not None:
            try:
                body = exc.response.json()
                if isinstance(body, dict) and body.get("detail"):
                    detail = f": {body['detail']}"
            except Exception:
                pass
        return None, f"{exc}{detail}"
    except Exception as exc:
        return None, str(exc)


@st.cache_data(ttl=15)
def cached_api_get(path: str) -> tuple[Any, str | None]:
    """Cached GET helper to avoid redundant N+1 requests across reruns."""
    return api(path)


def color_score(val: float, invert: bool = False) -> str:
    """Return CSS style for 0-10 score cells (invert=True for higher-is-worse metrics)."""
    if pd.isna(val):
        return ""
    effective = (10.0 - float(val)) if invert else float(val)
    if effective >= 8:
        return "background-color: #c6efce; color: #276221"
    elif effective >= 5:
        return "background-color: #ffeb9c; color: #9c5700"
    else:
        return "background-color: #ffc7ce; color: #9c0006"


def style_scores(
    df: pd.DataFrame,
    normal_cols: list[str],
    inverted_cols: list[str] | None = None,
    float_fmt: str = "{:.1f}",
):
    """Apply color_score styling and numeric formatting to score columns."""
    present_normal = [c for c in normal_cols if c in df.columns]
    present_inv = [c for c in (inverted_cols or []) if c in df.columns]
    styler = df.style
    if present_normal:
        styler = styler.map(color_score, subset=present_normal)
    if present_inv:
        styler = styler.map(lambda v: color_score(v, invert=True), subset=present_inv)
    fmt_cols = {c: float_fmt for c in present_normal + present_inv}
    if fmt_cols:
        styler = styler.format(fmt_cols, na_rep="")
    return styler


def render_waterfall(nodes: list[dict[str, Any]]) -> None:
    """Render a horizontal Plotly timeline (waterfall) of agent nodes."""
    running_offset = 0.0
    rows = []
    for idx, n in enumerate(nodes):
        dur = float(n.get("duration_ms") or 0.0)
        start = n.get("start_offset_ms")
        if start is None:
            start = running_offset
        else:
            start = float(start)
        running_offset = max(running_offset, start + dur)

        agent = n.get("agent_name") or f"node-{idx}"
        span = n.get("span_name") or ""
        # Plotly renders a subset of HTML in labels, and trace text is untrusted.
        label = html.escape(f"{idx + 1}. {agent}" + (f": {span}" if span else ""))
        err = n.get("error") or ""
        rows.append({
            "label": label,
            "start": start,
            "bar_width": max(dur, 0.5),
            "duration": dur,
            "error": err,
            "color": "#d9534f" if err else "#4c78a8",
        })

    if not rows:
        return

    hover_texts = [
        (
            f"{r['label']}<br>"
            f"Start: {r['start']:.1f} ms | Duration: {r['duration']:.1f} ms"
            + (f"<br>Error: {html.escape(str(r['error']))}" if r["error"] else "")
        )
        for r in rows
    ]

    fig = go.Figure(
        go.Bar(
            x=[r["bar_width"] for r in rows],
            y=[r["label"] for r in rows],
            base=[r["start"] for r in rows],
            orientation="h",
            marker_color=[r["color"] for r in rows],
            hovertext=hover_texts,
            hoverinfo="text",
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(
        xaxis_title="Offset (ms)",
        yaxis_title="",
        height=max(200, 40 * len(rows) + 80),
        margin=dict(l=10, r=10, t=20, b=30),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🔭 AgentWatch")
st.caption("LLM Agent Observability & RAG Evaluation Platform")

tab1, tab2, tab3 = st.tabs(["📊 Live Traces", "🧪 RAG Eval", "🚨 Hallucination"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — LIVE TRACES
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    if st.button("🔄 Refresh runs"):
        cached_api_get.clear()
        st.rerun()

    # ── Stats KPI row & cost-per-day chart ─────────────────────────────────
    stats, stats_err = cached_api_get("/stats")
    if stats_err or not isinstance(stats, dict):
        st.caption(f"Stats unavailable: {stats_err or 'no data'}")
    else:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Runs", stats.get("run_count", 0))
        err_cnt = stats.get("error_count", 0)
        err_rate = float(stats.get("error_rate", 0) or 0) * 100
        k2.metric("Errors", f"{err_cnt} ({err_rate:.1f}%)")
        k3.metric("Total Tokens", f"{stats.get('total_tokens', 0):,}")
        k4.metric("Total Cost", f"${stats.get('total_cost_usd', 0):.4f}")
        p50 = stats.get("p50_duration_ms", 0)
        p95 = stats.get("p95_duration_ms", 0)
        k5.metric("P50 / P95 ms", f"{p50:.0f} / {p95:.0f}")

        by_day = stats.get("by_day") or []
        if by_day:
            day_df = pd.DataFrame(by_day)
            if "date" in day_df.columns and "cost_usd" in day_df.columns:
                st.caption("Cost per Day (USD)")
                st.bar_chart(day_df.set_index("date")["cost_usd"])

    runs_data, runs_err = cached_api_get("/runs?limit=100")
    if runs_err:
        st.error(f"Could not reach API: {runs_err}")
        st.info("Start the API with: `uvicorn src.api.main:app --reload`")
    elif not runs_data:
        st.info("No runs yet. Wrap your agent's steps in `agent_span()` and call `export_runs()` "
                "when the run finishes — or try `python examples/example_agent.py`.")
    else:
        df = pd.DataFrame(runs_data)

        # ── Filters ────────────────────────────────────────────────────────
        fc1, fc2 = st.columns(2)
        statuses = sorted(df["status"].dropna().unique().tolist()) if "status" in df.columns else []
        models = sorted(df["model"].dropna().unique().tolist()) if "model" in df.columns else []
        status_filter = fc1.selectbox("Filter by status", ["All"] + statuses)
        model_filter = fc2.selectbox("Filter by model", ["All"] + models)

        filtered_df = df
        if status_filter != "All" and "status" in filtered_df.columns:
            filtered_df = filtered_df[filtered_df["status"] == status_filter]
        if model_filter != "All" and "model" in filtered_df.columns:
            filtered_df = filtered_df[filtered_df["model"] == model_filter]

        # ── Summary table ──────────────────────────────────────────────────
        st.subheader(f"Recent Runs ({len(filtered_df)})")
        if filtered_df.empty:
            st.info("No runs match the selected filters.")
        else:
            display_cols = [c for c in ["run_id", "timestamp", "model", "total_tokens",
                                        "total_cost_usd", "total_duration_ms",
                                        "node_count", "status"] if c in filtered_df.columns]
            st.dataframe(filtered_df[display_cols], use_container_width=True)

            # ── Run detail ─────────────────────────────────────────────────
            st.subheader("Run Detail")
            run_meta = {
                row["run_id"]: row
                for _, row in filtered_df.iterrows()
                if "run_id" in row and pd.notna(row["run_id"])
            }
            run_ids = list(run_meta.keys())

            def format_run_label(rid: str) -> str:
                r = run_meta.get(rid, {})
                parts = [
                    str(r.get("label") or r.get("model") or "run"),
                    str(r.get("timestamp") or "")[:19],
                    str(r.get("status") or "—"),
                    rid[:8],
                ]
                return " | ".join(p for p in parts if p)

            selected = st.selectbox("Select a run", run_ids, format_func=format_run_label)
            if selected:
                detail, detail_err = cached_api_get(f"/runs/{selected}")
                if detail_err or not isinstance(detail, dict):
                    st.error(detail_err or "Failed to load run detail.")
                else:
                    if detail.get("error"):
                        st.error(f"Run error: {detail['error']}")

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Total Tokens",  detail.get("total_tokens", 0))
                    c2.metric("Cost (USD)",    f"${detail.get('total_cost_usd', 0):.6f}")
                    c3.metric("Duration (ms)", f"{detail.get('total_duration_ms', 0):.1f}")
                    c4.metric("Status",        detail.get("status", "—"))

                    nodes = detail.get("nodes", [])
                    if nodes:
                        st.markdown("**Execution Timeline**")
                        render_waterfall(nodes)

                        st.markdown("**Per-Node Breakdown**")
                        node_df = pd.DataFrame([{
                            "Agent":         n.get("agent_name"),
                            "Span":          n.get("span_name"),
                            "Duration ms":   n.get("duration_ms"),
                            "Input Tokens":  n.get("input_tokens"),
                            "Output Tokens": n.get("output_tokens"),
                            "Cost USD":      f"${n.get('cost_usd', 0):.6f}",
                            "Tool Calls":    len(n.get("tool_calls", [])),
                            "Error":         n.get("error") or "",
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

                    # ── Diagnosis section ──────────────────────────────────
                    st.markdown("**Diagnosis**")
                    diag, diag_err = cached_api_get(f"/runs/{selected}/diagnosis")
                    if diag_err or not isinstance(diag, dict):
                        st.caption(f"Diagnosis unavailable: {diag_err or 'no data'}")
                    else:
                        health = diag.get("health", "unknown")
                        summary = diag.get("summary", "")
                        source = diag.get("source", "")
                        badge = {"healthy": "🟢", "warning": "🟡", "critical": "🔴"}.get(health, "⚪")
                        st.markdown(f"{badge} **Health:** `{health}`" + (f" — {summary}" if summary else ""))
                        if source:
                            st.caption(f"Source: {source}")
                        findings = diag.get("findings") or []
                        if findings:
                            findings_df = pd.DataFrame([{
                                "Severity":   f.get("severity", ""),
                                "Rule":       f.get("rule", ""),
                                "Node":       f.get("node", ""),
                                "Message":    f.get("message", ""),
                                "Suggestion": f.get("suggestion", ""),
                            } for f in findings])
                            st.dataframe(findings_df, use_container_width=True)
                        else:
                            st.success("No diagnostic findings.")

                    # Delete button
                    if st.button(f"🗑 Delete run {selected[:8]}…"):
                        _, del_err = api(f"/runs/{selected}", method="DELETE")
                        if del_err:
                            st.error(f"Failed to delete run: {del_err}")
                        else:
                            cached_api_get.clear()
                            st.success("Run deleted")
                            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — RAG EVAL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("RAG Evaluation Runs")
    if st.button("🔄 Refresh evals"):
        cached_api_get.clear()
        st.rerun()

    evals, evals_err = cached_api_get("/evals")
    if evals_err:
        st.error(f"Could not reach API: {evals_err}")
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
        st.dataframe(
            style_scores(eval_df[display_cols], score_cols, ["avg_hallucination_score"], float_fmt="{:.2f}"),
            use_container_width=True,
        )

        # Bar chart comparison (use label + short run_id so duplicate labels don't collapse)
        if len(evals) > 1 and all(c in eval_df.columns for c in score_cols):
            st.subheader("Score Comparison")
            chart_df = eval_df.copy()
            chart_df["_chart_label"] = [
                f"{row.get('label') or 'unlabeled'} ({str(row.get('run_id', ''))[:8]})"
                for _, row in chart_df.iterrows()
            ]
            chart_df = chart_df[["_chart_label"] + score_cols].set_index("_chart_label")
            st.bar_chart(chart_df)

        eval_meta = {
            row["run_id"]: row
            for _, row in eval_df.iterrows()
            if "run_id" in row and pd.notna(row["run_id"])
        }
        eval_ids = list(eval_meta.keys())

        def format_eval_label(rid: str) -> str:
            r = eval_meta.get(rid, {})
            parts = [
                str(r.get("label") or "unlabeled"),
                str(r.get("timestamp") or "")[:19],
                rid[:8],
            ]
            return " | ".join(p for p in parts if p)

        # ── Baseline vs Candidate Comparison ───────────────────────────────
        if len(eval_ids) >= 2:
            st.subheader("Compare Eval Runs")
            cc1, cc2 = st.columns(2)
            baseline_id = cc1.selectbox(
                "Baseline run",
                eval_ids,
                index=1,  # evals are newest first, so default to old -> new
                format_func=format_eval_label,
                key="eval_baseline",
            )
            candidate_id = cc2.selectbox(
                "Candidate run",
                eval_ids,
                index=0,
                format_func=format_eval_label,
                key="eval_candidate",
            )
            if baseline_id and candidate_id:
                cmp_path = f"/evals/compare?baseline={quote(baseline_id, safe='')}&candidate={quote(candidate_id, safe='')}"
                cmp_data, cmp_err = cached_api_get(cmp_path)
                if cmp_err or not isinstance(cmp_data, dict):
                    st.caption(f"Comparison unavailable: {cmp_err or 'no data'}")
                else:
                    if cmp_data.get("passed", False):
                        st.success("✅ PASS — Candidate meets baseline quality")
                    else:
                        st.error("❌ FAIL — Regression detected")
                    for reason in cmp_data.get("reasons") or []:
                        st.caption(f"• {reason}")
                    metrics = cmp_data.get("metrics") or []
                    if metrics:
                        st.dataframe(pd.DataFrame(metrics), use_container_width=True)
                    regressed = cmp_data.get("regressed_samples") or []
                    if regressed:
                        st.markdown("**Regressed Samples**")
                        st.dataframe(pd.DataFrame(regressed), use_container_width=True)

        # Detail view
        st.subheader("Eval Run Detail")
        sel_eval = st.selectbox("Select eval run", eval_ids, format_func=format_eval_label)
        if sel_eval:
            detail, detail_err = cached_api_get(f"/evals/{sel_eval}")
            if detail_err or not isinstance(detail, dict):
                st.error(detail_err or "Failed to load eval detail.")
            else:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Avg Overall",     f"{detail.get('avg_overall', 0):.1f}/10")
                c2.metric("Faithfulness",    f"{detail.get('avg_faithfulness', 0):.1f}/10")
                c3.metric("Hallucination ↓", f"{detail.get('avg_hallucination_score', 0):.1f}/10")
                c4.metric("Halluc. Rate",    f"{detail.get('hallucination_rate', 0)*100:.0f}%")

                samples = detail.get("samples", [])
                if samples:
                    st.markdown("**Per-Sample Scores**")
                    sample_rows = []
                    for s in samples:
                        scores = s.get("scores", {}) or {}
                        score_err = scores.get("error")
                        row: dict[str, Any] = {
                            "Question": s.get("question", "")[:80],
                            "Status":   f"Failed: {score_err}" if score_err else "OK",
                        }
                        if score_err:
                            row.update({
                                "Faithfulness":  None,
                                "Relevance":     None,
                                "Recall":        None,
                                "Hallucination": None,
                                "Overall":       None,
                            })
                        else:
                            row.update({
                                "Faithfulness":  scores.get("faithfulness", 0),
                                "Relevance":     scores.get("answer_relevance", 0),
                                "Recall":        scores.get("context_recall", 0),
                                "Hallucination": scores.get("hallucination_score", 0),
                                "Overall":       scores.get("overall", 0),
                            })
                        sample_rows.append(row)
                    sample_df = pd.DataFrame(sample_rows)
                    st.dataframe(
                        style_scores(
                            sample_df,
                            ["Faithfulness", "Relevance", "Recall", "Overall"],
                            ["Hallucination"],
                        ),
                        use_container_width=True,
                    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — HALLUCINATION MONITOR
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Hallucination Monitor")
    st.caption("Samples where LLM-as-judge flagged hallucination_score > 5")
    if st.button("🔄 Refresh hallucinations"):
        cached_api_get.clear()
        st.rerun()

    # Load all eval runs and extract flagged samples
    evals_all, evals_all_err = cached_api_get("/evals")
    if evals_all_err:
        st.error(evals_all_err)
    elif not evals_all:
        st.info("No eval runs yet. Run `python examples/run_eval.py` to score some answers.")
    else:
        flagged = []
        for e_summary in evals_all:
            rid = e_summary.get("run_id")
            if not rid:
                continue
            detail, detail_err = cached_api_get(f"/evals/{rid}")
            if detail_err or not isinstance(detail, dict):
                continue
            for s in detail.get("samples", []):
                scores = s.get("scores", {}) or {}
                if scores.get("error"):
                    continue
                h_score = scores.get("hallucination_score", 0)
                if h_score > 5:
                    flagged.append({
                        "Eval Run":       e_summary.get("label", rid[:8]),
                        "Question":       s.get("question", "")[:80],
                        "Answer snippet": s.get("answer", "")[:120],
                        "Halluc. Score":  h_score,
                        "Overall":        scores.get("overall", 0),
                        "Claims":         ", ".join(scores.get("hallucinated_claims", [])),
                    })

        if not flagged:
            st.success("✅ No hallucinations flagged (score > 5) across all eval runs.")
        else:
            st.warning(f"⚠️ {len(flagged)} sample(s) flagged for potential hallucination")
            flagged_df = pd.DataFrame(flagged)
            st.dataframe(
                style_scores(flagged_df, ["Overall"], ["Halluc. Score"]),
                use_container_width=True,
            )

    # Manual score tool
    st.subheader("Score a Single Response")
    with st.form("score_form"):
        q = st.text_area("Question")
        c = st.text_area("Context (retrieved chunks)")
        a = st.text_area("Answer (LLM output)")
        submitted = st.form_submit_button("Score with LLM judge")
        if submitted and q and c and a:
            result, score_err = api("/eval/score", method="POST",
                                    json={"question": q, "context": c, "answer": a})
            if score_err or not isinstance(result, dict):
                st.error(score_err or "Failed to score response.")
            elif result.get("error"):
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

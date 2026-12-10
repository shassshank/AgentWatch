"""
Ship finished spans out of the agent process.

Spans are captured in memory inside whichever process ran the agent, so the
API (a separate process) never sees them. Call export_runs() at the end of an
agent run: it turns this process's spans into RunRecords and sends each to
POST /runs on the API. If the API is unreachable it writes them straight to
the shared data folder (AW_DATA_DIR) instead, where the API reads them too.
"""
from __future__ import annotations

from src.client import post_json
from src.storage.run_store import save_run
from src.tracing.span_processor import group_spans_by_run, spans_to_run_record
from src.tracing.tracer import clear_spans, get_finished_spans


def export_runs(api_base: str | None = None, clear: bool = True) -> dict[str, list[str]]:
    """
    Export every finished span in this process as run records.

    Returns {"sent": [...run ids posted to the API], "saved_locally": [...run ids written to disk]}.
    """
    result: dict[str, list[str]] = {"sent": [], "saved_locally": []}
    spans = get_finished_spans()
    for run_id, run_spans in group_spans_by_run(spans).items():
        record = spans_to_run_record(list(run_spans))
        if record is None:
            continue
        if post_json("/runs", record.to_dict(), base=api_base):
            result["sent"].append(run_id)
        else:
            save_run(record)
            result["saved_locally"].append(run_id)
    if clear:
        clear_spans()
    return result

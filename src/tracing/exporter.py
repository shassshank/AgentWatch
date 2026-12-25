"""
Ship finished spans out of the agent process.

Spans are captured in memory inside whichever process ran the agent, so the
API (a separate process) never sees them. Call export_runs() at the end of an
agent run: it turns this process's spans into RunRecords and sends each to
POST /runs on the API. If the API is unreachable it writes them straight to
the shared data folder (AW_DATA_DIR) instead, where the API reads them too.
"""
from __future__ import annotations

import logging

from src.client import post_json
from src.storage.run_store import save_run
from src.tracing.span_processor import group_spans_by_run, spans_to_run_record
from src.tracing.tracer import get_finished_spans, remove_spans


logger = logging.getLogger(__name__)


def export_runs(api_base: str | None = None, clear: bool = True) -> dict[str, list[str]]:
    """
    Export every finished span in this process as run records.

    Returns {"sent": [...run ids posted to the API],
             "saved_locally": [...run ids written to disk],
             "failed": [...run ids that could be neither sent nor saved]}.

    One failing run never stops the others. With clear=True only the exported
    spans are dropped: those of failed runs, and any that finish while the
    export is running, stay in memory for the next call. A record replaces an
    earlier one with the same run id, so export once the run has finished.
    """
    result: dict[str, list[str]] = {"sent": [], "saved_locally": [], "failed": []}
    for run_id, run_spans in group_spans_by_run(get_finished_spans()).items():
        try:
            record = spans_to_run_record(run_spans)
            if record is None:
                continue
            if post_json("/runs", record.to_dict(), base=api_base):
                outcome = "sent"
            else:
                save_run(record)
                outcome = "saved_locally"
        except Exception as exc:
            logger.warning("AgentWatch could not export run %r: %s", run_id, exc)
            result["failed"].append(run_id)
            continue
        result[outcome].append(run_id)
        if clear:
            remove_spans(run_spans)
    return result

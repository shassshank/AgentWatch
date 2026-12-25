"""Crash-safe file writes: readers see either the old content or the new, never half a file."""
from __future__ import annotations

import os
import uuid
from pathlib import Path


def atomic_write_text(path: str | Path, text: str) -> None:
    """Write text as UTF-8 to a temp file in the same folder, then os.replace() it into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name[:100]}.{uuid.uuid4().hex}.tmp"
    try:
        # Plain open (not mkstemp) so the file keeps normal umask permissions:
        # the data folder may be shared between containers with different users.
        with open(tmp, "x", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

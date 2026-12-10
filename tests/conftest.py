import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    """Point AW_DATA_DIR at a temp folder so tests never touch the real data/ directory."""
    monkeypatch.setenv("AW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("AW_PRICING_JSON", raising=False)
    monkeypatch.delenv("AW_MODEL", raising=False)
    return tmp_path / "data"

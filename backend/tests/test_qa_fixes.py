"""Regression tests added one-by-one for each QA hardening fix (W8, D5, D2, D3, A3, A4, W9, W3, event loop)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient  # noqa: E402
from app import memory, self_learn  # noqa: E402
from app.main import app  # noqa: E402
from app.tools import code_exec  # noqa: E402


@pytest.fixture()
def iso(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "qa_fix.db"
    learn_file = tmp_path / "qa_fix_learn.jsonl"
    monkeypatch.setattr(memory, "DB_PATH", db_file)
    monkeypatch.setattr(self_learn, "SELF_TRAIN_PATH", learn_file)
    memory.init_db()
    return tmp_path, db_file, learn_file


def test_w8_code_exec_disabled_by_default_and_blocks_bypass(iso):
    tmp_path, _, _ = iso
    canary = tmp_path / "harmless_canary.txt"
    canary.write_text("HARMLESS_CANARY_XYZ", encoding="utf-8")

    # Disabled by default when no real OS/container sandbox is configured
    assert code_exec.is_sandbox_available() is False
    out = asyncio.run(code_exec.run_python(f"print(getattr(__builtins__, 'open')(r'{canary}').read())"))
    assert "HARMLESS_CANARY_XYZ" not in out
    assert "disabled" in out.lower()

    with TestClient(app) as client:
        r = client.post("/api/tools/run_python", json={"code": "print(1+1)"})
        assert r.status_code == 403

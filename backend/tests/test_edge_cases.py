"""Edge-to-edge test suite covering security, boundaries, Unicode, errors, caching, and routing."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
import sys
from unittest.mock import AsyncMock, MagicMock, patch

from docx import Document
from fastapi.testclient import TestClient
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import main as main_mod  # noqa: E402
from app import memory, self_learn  # noqa: E402
from app.agent import (  # noqa: E402
    _could_be_tool_prefix,
    _extract_tool_call,
    estimate_tokens,
    needs_live_web_search,
)
from app.main import app  # noqa: E402
from app.rag import chunk_text, extract_text_from_bytes, search_docs  # noqa: E402
from app.tools import web_search as ws_mod  # noqa: E402
from app.tools.code_exec import run_python  # noqa: E402
from app.tools.web_search import _is_real_url, clean_search_query  # noqa: E402


@pytest.fixture()
def iso_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "edge_agent.db"
    train_file = tmp_path / "edge_self_train.jsonl"
    monkeypatch.setattr(memory, "DB_PATH", db_file)
    monkeypatch.setattr(self_learn, "SELF_TRAIN_PATH", train_file)
    ws_mod._SEARCH_CACHE.clear()
    memory.init_db()
    return db_file, train_file


def test_sql_injection_unicode_and_boundary_crud(iso_env):
    with TestClient(app) as client:
        cid = client.post("/api/conversations").json()["id"]

        # SQL injection attempt must be neutralized by parameterized queries
        malicious = "'; DROP TABLE conversations; --"
        assert client.get(f"/api/conversations?q={malicious}").json() == []
        assert client.get("/api/conversations").status_code == 200

        # Unicode / emoji title rename & search
        uni_title = "₹ USD/INR 日本語 🚀"
        r_ren = client.patch(f"/api/conversations/{cid}", json={"title": uni_title})
        assert r_ren.json()["title"] == uni_title
        assert any(c["id"] == cid for c in client.get("/api/conversations?q=日本語").json())

        # Whitespace-only rename falls back cleanly
        assert client.patch(f"/api/conversations/{cid}", json={"title": "   "}).json()["title"] == "New Chat"

        # Very long title capped at 80 chars
        long_title = "A" * 200
        assert len(client.patch(f"/api/conversations/{cid}", json={"title": long_title}).json()["title"]) == 80

        # Truncate nonexistent message & delete nonexistent conversation
        assert client.post(f"/api/conversations/{cid}/truncate", json={"from_message_id": 999999}).json() == {
            "deleted": 0
        }
        assert client.delete("/api/conversations/does-not-exist").json() == {"deleted": True}


def test_cloud_provider_flag_in_models(iso_env, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(main_mod, "CLOUD_API_BASE", "https://api.example.com/v1")
    monkeypatch.setattr(main_mod, "CLOUD_MODEL", "llama-3.3-70b")
    with TestClient(app) as client:
        with patch("app.main.list_local_models", new=AsyncMock(return_value=["qwen2.5:3b"])):
            data = client.get("/api/models").json()
            assert data["cloud_enabled"] is True
            assert data["cloud_model"] == "llama-3.3-70b"


def test_document_extraction_and_per_chat_edge_cases(iso_env):
    assert chunk_text("") == []
    assert chunk_text("   \n\t  ") == []

    # CSV with quoted commas, empty rows, and Unicode
    raw_csv = 'city,note,amount\n"Mumbai, India","Paid ₹500",500\n,,\nHyderabad,OK,100\n'.encode("utf-8")
    csv_out = extract_text_from_bytes("ledger.csv", raw_csv)
    assert "Mumbai, India" in csv_out
    assert "₹500" in csv_out
    assert "Hyderabad, OK, 100" in csv_out

    # DOCX with both paragraphs and table rows
    doc = Document()
    doc.add_paragraph("Header paragraph")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Key"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "Model"
    table.cell(1, 1).text = "Qwen2.5"
    buf = io.BytesIO()
    doc.save(buf)
    docx_out = extract_text_from_bytes("spec.docx", buf.getvalue())
    assert "Header paragraph" in docx_out
    assert "Model | Qwen2.5" in docx_out

    # Empty chat search does not leak other chats' docs
    c1 = memory.create_conversation("A")["id"]
    c2 = memory.create_conversation("B")["id"]
    memory.store_doc_chunks("secret.txt", ["top secret"], [[1.0, 0.0]], conversation_id=c1)
    with patch("app.rag.embed_text", new=AsyncMock(return_value=[1.0, 0.0])):
        assert "No uploaded documents in this chat" in asyncio.run(search_docs("secret", conversation_id=c2))

    # Embedding failure handled gracefully
    with patch("app.rag.embed_text", new=AsyncMock(side_effect=RuntimeError("ollama offline"))):
        assert "Document search error" in asyncio.run(search_docs("anything", conversation_id=c1))

    # Whitespace-only upload indexes 0 chunks without error
    with TestClient(app) as client:
        r = client.post(
            "/api/upload",
            data={"conversation_id": c2},
            files={"file": ("blank.txt", b"   \n\t  ", "text/plain")},
        )
        assert r.status_code == 200
        assert r.json()["chunks_indexed"] == 0


@pytest.mark.parametrize(
    "bad_code",
    [
        "from os import system\nsystem('whoami')",
        "import subprocess as sp\nsp.run(['dir'])",
        "from pathlib import Path\nPath('.')",
        "import socket",
        "eval('1+1')",
        "exec('x=1')",
        "__import__('os')",
        "open('test.txt', 'w')",
        "getattr(__builtins__, 'open')('test.txt')",
        "def broken(:",
    ],
)
def test_sandbox_blocks_dangerous_code(bad_code: str):
    # Disabled by default when no Docker sandbox is configured: zero host execution
    out = asyncio.run(run_python(bad_code))
    assert "disabled" in out.lower()


def test_sandbox_output_truncation():
    import subprocess
    fake_proc = MagicMock(stdout="x" * 5000, stderr="")
    with (
        patch("app.tools.code_exec.is_sandbox_available", return_value=True),
        patch("app.tools.code_exec.subprocess.run", return_value=fake_proc),
    ):
        out = asyncio.run(run_python("print('x' * 5000)"))
        assert len(out) == 3000


def test_web_search_query_url_and_cache_edge_cases(iso_env):
    assert clean_search_query("   ") == ""
    assert clean_search_query("can you search current btc price??") == "current btc price"
    assert clean_search_query("tell me the dollar in to inr.") == "dollar to inr"
    assert clean_search_query("please check weather today.") == "weather today"

    # Reject unsafe/redirect URLs
    assert _is_real_url("javascript:alert(1)") is False
    assert _is_real_url("ftp://example.com/file") is False
    assert _is_real_url("/go/v1/tracking") is False
    assert _is_real_url("") is False
    assert _is_real_url("https://example.com/page") is True

    # Cache hit avoids calling DDGS a second time
    fake_ddgs_instance = MagicMock()
    fake_ddgs_instance.__enter__.return_value = fake_ddgs_instance
    fake_ddgs_instance.text.return_value = [
        {"title": "Example", "href": "https://example.com", "body": "Fresh live snippet"}
    ]
    with patch("app.tools.web_search.DDGS", return_value=fake_ddgs_instance) as mock_cls:
        t1, s1 = asyncio.run(ws_mod.web_search_structured("test cache query"))
        t2, s2 = asyncio.run(ws_mod.web_search_structured("test cache query"))
        assert mock_cls.call_count == 1
        assert t1 == t2 and s1 == s2
        assert s1[0]["url"] == "https://example.com"


def test_classifier_and_prefix_edge_cases():
    assert estimate_tokens("") == 0
    assert estimate_tokens("a") == 1

    # Tool prefix matcher must NOT hold back ```python or normal dicts
    assert _could_be_tool_prefix("```") is True
    assert _could_be_tool_prefix("```t") is True
    assert _could_be_tool_prefix('{"t') is True
    assert _could_be_tool_prefix("```python") is False
    assert _could_be_tool_prefix('{"name": "Alice"}') is False
    assert _could_be_tool_prefix("Hello") is False

    assert _extract_tool_call("") is None
    assert _extract_tool_call("{bad json}") is None
    assert _extract_tool_call("```python\nx = {1: 2}\n```") is None

    # Live classifier edge cases
    assert needs_live_web_search("rate limiting in FastAPI") is False
    assert needs_live_web_search("alternating current vs direct current") is False
    assert needs_live_web_search("exchange sort algorithm in C") is False
    assert needs_live_web_search("current branch in git") is False
    assert needs_live_web_search("who is the current CEO of Google") is True
    assert needs_live_web_search("exchange rate USD to EUR") is True
    assert needs_live_web_search("write a python script to fetch current bitcoin price") is False


def test_agent_modes_and_error_resilience(iso_env):
    _, train_file = iso_env
    with TestClient(app) as client:
        cid = client.post("/api/conversations").json()["id"]

        # 1. use_tools=False skips live web search even on live keywords
        async def direct_stream(*args, **kwargs):
            yield "Direct offline reply."

        with (
            patch("app.agent.web_search_structured", new=AsyncMock()) as mock_ws,
            patch("app.agent.chat_stream", side_effect=direct_stream),
        ):
            resp = client.post(
                "/api/chat",
                json={"conversation_id": cid, "message": "current USD to INR", "use_tools": False},
            )
            assert mock_ws.call_count == 0
            assert "Direct offline reply." in resp.text

        # 2. force_web_search=True triggers search even for non-live prompts
        with (
            patch("app.agent.web_search_structured", new=AsyncMock(return_value=("Web search failed: offline", []))) as mock_ws,
            patch("app.agent.chat_stream", side_effect=direct_stream),
        ):
            resp = client.post(
                "/api/chat",
                json={"conversation_id": cid, "message": "explain recursion", "force_web_search": True},
            )
            assert mock_ws.call_count == 1
            # Failed web search must NOT pollute self_train.jsonl
            assert not train_file.exists() or train_file.read_text(encoding="utf-8").strip() == ""

        # 3. auto_approve_code=True executes safe Python and continues loop
        calls = 0

        async def code_loop_stream(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                yield '```tool\n{"tool": "run_python", "input": "print(9 * 9)"}\n```'
            else:
                yield "The result is 81."

        with (
            patch("app.agent.is_sandbox_available", return_value=True),
            patch("app.agent.run_python", new=AsyncMock(return_value="81")),
            patch("app.agent.chat_stream", side_effect=code_loop_stream),
        ):
            resp = client.post(
                "/api/chat",
                json={"conversation_id": cid, "message": "9*9", "auto_approve_code": True},
            )
            events = [json.loads(l[6:]) for l in resp.text.splitlines() if l.startswith("data: ")]
            assert any(e["type"] == "tool_result" and e["output"].strip() == "81" for e in events)
            assert "81" in "".join(e["content"] for e in events if e["type"] == "token")

        # 4. Mid-stream exception emits SSE error event cleanly instead of 500 crash
        async def broken_stream(*args, **kwargs):
            raise RuntimeError("Ollama crashed")
            yield ""  # pragma: no cover

        with patch("app.agent.chat_stream", side_effect=broken_stream):
            resp = client.post(
                "/api/chat",
                json={"conversation_id": cid, "message": "trigger error", "use_tools": False},
            )
            assert resp.status_code == 200
            events = [json.loads(l[6:]) for l in resp.text.splitlines() if l.startswith("data: ")]
            assert any(e["type"] == "error" and "Ollama crashed" in e["content"] for e in events)

    # Empty Q or A skipped in self_learn
    asyncio.run(self_learn.record_learned_example("", "ctx", "ans", train_path=train_file))
    asyncio.run(self_learn.record_learned_example("q", "ctx", "   ", train_path=train_file))
    assert not train_file.exists() or train_file.read_text(encoding="utf-8").strip() == ""

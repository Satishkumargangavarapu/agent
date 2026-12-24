"""Comprehensive test suite for the FastAPI AI Agent backend."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
import sys
from unittest.mock import AsyncMock, patch

from docx import Document
from fastapi.testclient import TestClient
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import memory, self_learn  # noqa: E402
from app.agent import (  # noqa: E402
    _build_context_window,
    _extract_tool_call,
    _trim_history,
    estimate_tokens,
    looks_uncertain,
    needs_live_web_search,
)
from app.main import app  # noqa: E402
from app.rag import chunk_text, extract_text_from_bytes  # noqa: E402
from app.tools.code_exec import build_docker_command, run_python  # noqa: E402
from app.tools.web_search import _format_source_label, _is_real_url, clean_search_query, web_search  # noqa: E402


@pytest.fixture()
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_agent.db"
    train_file = tmp_path / "self_train.jsonl"
    monkeypatch.setattr(memory, "DB_PATH", db_file)
    monkeypatch.setattr(self_learn, "SELF_TRAIN_PATH", train_file)
    memory.init_db()
    return db_file


def test_health_and_models(temp_db):
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json() == {"status": "ok"}

        with patch("app.main.list_local_models", new=AsyncMock(return_value=["qwen2.5:3b"])):
            r_models = client.get("/api/models")
            assert r_models.status_code == 200
            data = r_models.json()
            assert "qwen2.5:3b" in data["ollama"]
            assert "cloud_enabled" in data


def test_conversation_crud_rename_search_and_truncate(temp_db):
    with TestClient(app) as client:
        conv = client.post("/api/conversations").json()
        cid = conv["id"]

        # Rename
        r_ren = client.patch(f"/api/conversations/{cid}", json={"title": "Python Roadmap"})
        assert r_ren.status_code == 200
        assert r_ren.json()["title"] == "Python Roadmap"

        # Add messages and test search
        m1 = memory.add_message(cid, "user", "Hello world")
        m2 = memory.add_message(cid, "assistant", "Hi there!")
        memory.add_message(cid, "user", "Explain recursion")
        memory.add_message(cid, "assistant", "Recursion calls itself.")

        found = client.get("/api/conversations?q=recursion").json()
        assert any(c["id"] == cid for c in found)
        missing = client.get("/api/conversations?q=nonexistent_xyz").json()
        assert missing == []

        # Truncate from message m2 onward (edit/regenerate)
        r_trunc = client.post(f"/api/conversations/{cid}/truncate", json={"from_message_id": m2})
        assert r_trunc.json()["deleted"] == 3
        remaining = client.get(f"/api/conversations/{cid}/messages").json()
        assert len(remaining) == 1 and remaining[0]["id"] == m1

        # Delete
        r_del = client.delete(f"/api/conversations/{cid}")
        assert r_del.json() == {"deleted": True}


def test_per_chat_rag_docx_and_csv(temp_db):
    assert len(chunk_text("A" * 1500, chunk_size=700, overlap=100)) == 3
    assert extract_text_from_bytes("notes.txt", b"Hello RAG world") == "Hello RAG world"

    # CSV extraction
    csv_text = extract_text_from_bytes("data.csv", b"name,score\nAlice,95\nBob,88\n")
    assert "Alice, 95" in csv_text

    # DOCX extraction
    doc = Document()
    doc.add_paragraph("Project alpha launch notes")
    buf = io.BytesIO()
    doc.save(buf)
    docx_text = extract_text_from_bytes("notes.docx", buf.getvalue())
    assert "Project alpha launch notes" in docx_text

    # Per-chat isolation
    c1 = memory.create_conversation("Chat 1")["id"]
    c2 = memory.create_conversation("Chat 2")["id"]
    memory.store_doc_chunks("cat.txt", ["cats and dogs"], [[1.0, 0.0, 0.0]], conversation_id=c1)
    memory.store_doc_chunks("phys.txt", ["quantum physics"], [[1.0, 0.0, 0.0]], conversation_id=c2)

    hits_c1 = memory.search_doc_chunks([1.0, 0.0, 0.0], top_k=2, conversation_id=c1)
    assert [h["source"] for h in hits_c1] == ["cat.txt"]
    assert [d["source"] for d in memory.list_chat_docs(c2)] == ["phys.txt"]

    memory.delete_conversation(c1)
    assert memory.list_chat_docs(c1) == []


def test_code_exec_sandbox_safety():
    # Disabled by default — no host execution permitted
    assert "disabled" in asyncio.run(run_python("print(6 * 7)")).lower()
    assert "disabled" in asyncio.run(run_python("import os\nprint(1)")).lower()
    # Docker sandbox command enforces no network, read-only rootfs, memory/CPU/pid caps, non-root
    cmd = build_docker_command()
    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--memory=128m" in cmd
    assert "--pids-limit=32" in cmd
    assert "--user=65534:65534" in cmd
    assert "-v" not in cmd and "--volume" not in cmd


def test_web_search_error_handling():
    with patch("app.tools.web_search._search_structured_sync", return_value=("[1] Result", [])):
        res = asyncio.run(web_search("python fastapi"))
        assert "Result" in res

    with patch("app.tools.web_search._search_structured_sync", side_effect=RuntimeError("network down")):
        res = asyncio.run(web_search("python fastapi"))
        assert "Web search failed" in res


def test_smart_search_classifier_and_rolling_memory(temp_db):
    # Tool extraction & URL hygiene
    assert _extract_tool_call('```tool\n{"tool": "web_search", "input": "news",}\n```') == {
        "tool": "web_search",
        "input": "news",
    }
    assert _extract_tool_call('{"tool": "bad_tool", "input": "x"}') is None
    assert _format_source_label("/go/v1/AcqCgm3hTTTYaytj2AEr6SDH6yX8Bhz") == ""
    assert _is_real_url("/go/v1/AcqCgm3hTTTYaytj2AEr6SDH6yX8Bhz") is False
    assert _is_real_url("https://www.xe.com/currencyconverter/") is True

    # Smart classifier: live queries True, technical/physics false positives False
    assert needs_live_web_search("what is the current dollar in to inr") is True
    assert needs_live_web_search("search latest AI news") is True
    assert needs_live_web_search("explain learning rate in neural networks") is False
    assert needs_live_web_search("what is electric current in physics") is False
    assert needs_live_web_search("how to check current directory in bash") is False
    assert needs_live_web_search("write a python function for fibonacci") is False
    assert clean_search_query("what is the current dollar in to inr?") == "current dollar to inr"

    # Script-aware token estimator & rolling summary
    assert 100 <= estimate_tokens("a" * 400) <= 130
    assert estimate_tokens("న" * 100) > estimate_tokens("a" * 100)
    cid = memory.create_conversation("Long Chat")["id"]
    long_history = []
    for i in range(6):
        long_history.append({"role": "user", "content": f"Question {i}: " + ("word " * 120)})
        long_history.append({"role": "assistant", "content": f"Answer {i}: " + ("info " * 120)})

    summary, kept = _build_context_window(cid, long_history, token_budget=500)
    assert summary != ""
    assert len(kept) < len(long_history)
    assert memory.get_conversation(cid)["summary"] == summary


def test_history_orphan_cleanup():
    orphan_history = [
        {"role": "user", "content": "first"},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "dangling"},
    ]
    assert _trim_history(orphan_history) == [
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "reply"},
    ]


def test_live_web_search_citations_and_persistence(temp_db):
    with TestClient(app) as client:
        cid = client.post("/api/conversations").json()["id"]
        fake_sources = [{"title": "Xe", "url": "https://www.xe.com", "domain": "xe.com"}]

        async def fake_stream(messages, **kwargs):
            yield "1 USD is ₹92.81."

        with (
            patch(
                "app.agent.web_search_structured",
                new=AsyncMock(return_value=("[1] Xe (xe.com): $1 = ₹92.81", fake_sources)),
            ),
            patch("app.agent.chat_stream", side_effect=fake_stream),
        ):
            resp = client.post(
                "/api/chat",
                json={"conversation_id": cid, "message": "what is the current weather in Hyderabad", "model": "qwen2.5:3b"},
            )
            events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]
            assert any(e["type"] == "sources" and e["sources"] == fake_sources for e in events)
            saved_msgs = client.get(f"/api/conversations/{cid}/messages").json()
            assert saved_msgs[-1]["sources"] == fake_sources


def test_code_approval_gate_and_run_endpoint(temp_db):
    with TestClient(app) as client:
        cid = client.post("/api/conversations").json()["id"]

        async def fake_tool_stream(*args, **kwargs):
            yield '```tool\n{"tool": "run_python", "input": "print(21 * 2)"}\n```'

        with (
            patch("app.agent.is_sandbox_available", return_value=True),
            patch("app.agent.chat_stream", side_effect=fake_tool_stream),
        ):
            resp = client.post(
                "/api/chat",
                json={"conversation_id": cid, "message": "compute 21*2", "model": "qwen2.5:3b"},
            )
            events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]
            assert any(e["type"] == "approval_required" and e["tool"] == "run_python" for e in events)

        # Disabled by default -> 403
        assert client.post("/api/tools/run_python", json={"code": "print(21 * 2)"}).status_code == 403
        # When Docker sandbox is available -> executes through sandbox wrapper
        with (
            patch("app.main.is_sandbox_available", return_value=True),
            patch("app.main.run_python", new=AsyncMock(return_value="42")),
        ):
            r_exec = client.post("/api/tools/run_python", json={"code": "print(21 * 2)"})
            assert r_exec.status_code == 200 and r_exec.json()["output"] == "42"


def test_uncertainty_auto_web_search_and_self_learning(temp_db, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    train_file = tmp_path / "self_train.jsonl"
    monkeypatch.setattr(self_learn, "SELF_TRAIN_PATH", train_file)

    assert looks_uncertain("I don't know that without real-time access.") is True
    assert looks_uncertain("Python lists are mutable sequences.") is False

    asyncio.run(self_learn.record_learned_example("Who won?", "[1] Snippet", "Team A.", train_path=train_file))
    asyncio.run(self_learn.record_learned_example("who won?", "[1] Snippet", "Team A.", train_path=train_file))
    assert len(train_file.read_text(encoding="utf-8").splitlines()) == 1

    with TestClient(app) as client:
        assert client.get("/api/self-learn/status").json()["learned_examples"] == 1
        cid = client.post("/api/conversations").json()["id"]
        calls = 0

        async def fake_stream(messages, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                yield "I don't know the answer to that."
            else:
                yield "Updated answer from web."

        with (
            patch("app.agent.web_search_structured", new=AsyncMock(return_value=("[1] Xe: Live fact", []))),
            patch("app.agent.chat_stream", side_effect=fake_stream),
        ):
            resp = client.post(
                "/api/chat",
                json={"conversation_id": cid, "message": "Tell me an obscure fact", "model": "qwen2.5:3b"},
            )
            events = [json.loads(l[6:]) for l in resp.text.splitlines() if l.startswith("data: ")]
            assert any(e["type"] == "tool_call" and e["tool"] == "web_search" for e in events)
            assert "Updated answer from web." in "".join(e["content"] for e in events if e["type"] == "token")


def test_code_generation_streams_without_buffering(temp_db):
    with TestClient(app) as client:
        cid = client.post("/api/conversations").json()["id"]

        async def fake_code_stream(*args, **kwargs):
            for tok in ["```python\n", "def fib(n):\n", "    return n\n", "```"]:
                yield tok

        with patch("app.agent.chat_stream", side_effect=fake_code_stream):
            resp = client.post(
                "/api/chat",
                json={"conversation_id": cid, "message": "write a python function for fib", "model": "qwen2.5:3b"},
            )
            events = [json.loads(l[6:]) for l in resp.text.splitlines() if l.startswith("data: ")]
            token_events = [e for e in events if e["type"] == "token"]
            assert len(token_events) > 1
            assert "".join(e["content"] for e in token_events).startswith("```python")


def test_upload_per_chat(temp_db):
    with TestClient(app) as client:
        cid = client.post("/api/conversations").json()["id"]
        assert client.post("/api/upload", files={"file": ("empty.txt", b"", "text/plain")}).status_code == 400

        with patch("app.rag.embed_text", new=AsyncMock(return_value=[0.1, 0.2, 0.3])):
            r_ok = client.post(
                "/api/upload",
                data={"conversation_id": cid},
                files={"file": ("doc.txt", b"FastAPI is fast.", "text/plain")},
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["chunks_indexed"] == 1
            assert [d["source"] for d in client.get(f"/api/conversations/{cid}/docs").json()] == ["doc.txt"]

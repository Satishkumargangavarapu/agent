"""Comprehensive test suite for the FastAPI AI Agent backend."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import memory, self_learn  # noqa: E402
from app.agent import _extract_tool_call, _trim_history, looks_uncertain, needs_live_web_search  # noqa: E402
from app.main import app  # noqa: E402
from app.rag import chunk_text, extract_text_from_bytes  # noqa: E402
from app.tools.code_exec import run_python  # noqa: E402
from app.tools.web_search import _format_source_label, clean_search_query, web_search  # noqa: E402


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


def test_conversation_crud_and_messages(temp_db):
    with TestClient(app) as client:
        conv = client.post("/api/conversations").json()
        cid = conv["id"]

        convs = client.get("/api/conversations").json()
        assert any(c["id"] == cid for c in convs)

        memory.add_message(cid, "user", "Hello")
        memory.add_message(cid, "assistant", "Hi there!")
        msgs = client.get(f"/api/conversations/{cid}/messages").json()
        assert [m["content"] for m in msgs] == ["Hello", "Hi there!"]

        r_del = client.delete(f"/api/conversations/{cid}")
        assert r_del.json() == {"deleted": True}
        assert client.get(f"/api/conversations/{cid}/messages").json() == []


def test_rag_chunking_and_vector_search(temp_db):
    text = "A" * 1500
    chunks = chunk_text(text, chunk_size=700, overlap=100)
    assert len(chunks) == 3

    extracted = extract_text_from_bytes("notes.txt", b"Hello RAG world")
    assert extracted == "Hello RAG world"

    stored = memory.store_doc_chunks(
        "notes.txt",
        ["cats and dogs", "quantum physics"],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    assert stored == 2

    hits = memory.search_doc_chunks([0.95, 0.05, 0.0], top_k=1)
    assert len(hits) == 1
    assert hits[0]["content"] == "cats and dogs"


def test_code_exec_tool():
    out = asyncio.run(run_python("print(6 * 7)"))
    assert out == "42"

    err_out = asyncio.run(run_python("raise ValueError('boom')"))
    assert "ValueError: boom" in err_out

    timeout_out = asyncio.run(run_python("import time; time.sleep(10)"))
    assert "timed out" in timeout_out.lower()


def test_web_search_error_handling():
    with patch("app.tools.web_search._search_sync", return_value="[1] Result"):
        res = asyncio.run(web_search("python fastapi"))
        assert "Result" in res

    with patch("app.tools.web_search._search_sync", side_effect=RuntimeError("network down")):
        res = asyncio.run(web_search("python fastapi"))
        assert "Web search failed" in res


def test_tool_extraction_and_history_trimming():
    assert _extract_tool_call('```tool\n{"tool": "web_search", "input": "news",}\n```') == {
        "tool": "web_search",
        "input": "news",
    }
    assert _extract_tool_call('{"tool": "bad_tool", "input": "x"}') is None
    assert _extract_tool_call("Just a normal answer.") is None

    history = [{"role": "user", "content": "x" * 3500}, {"role": "assistant", "content": "ok"}] * 3
    trimmed = _trim_history(history)
    assert len(trimmed) < len(history)

    # Orphan consecutive user messages should collapse cleanly and never end with unanswered user turn
    orphan_history = [
        {"role": "user", "content": "first"},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "dangling"},
    ]
    cleaned = _trim_history(orphan_history)
    assert cleaned == [
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "reply"},
    ]

    # Bing redirect tracking URLs must be stripped to save prompt tokens
    assert _format_source_label("/go/v1/AcqCgm3hTTTYaytj2AEr6SDH6yX8Bhz") == ""
    assert _format_source_label("https://www.xe.com/currencyconverter/") == "xe.com"

    assert needs_live_web_search("what is the current dollar in to inr") is True
    assert needs_live_web_search("write a python function for fibonacci") is False
    assert needs_live_web_search("explain Python list comprehensions") is False
    assert clean_search_query("what is the current dollar in to inr?") == "current dollar to inr"


def test_live_web_search_auto_routing_in_chat(temp_db):
    with TestClient(app) as client:
        conv = client.post("/api/conversations").json()
        cid = conv["id"]

        async def fake_stream(messages, **kwargs):
            assert "92.81" in messages[-1]["content"]
            yield "1 USD is ₹92.81."

        with (
            patch("app.agent.web_search", new=AsyncMock(return_value="[1] Xe\nSnippet: $1 = ₹92.81")),
            patch("app.agent.chat_stream", side_effect=fake_stream),
        ):
            resp = client.post(
                "/api/chat",
                json={
                    "conversation_id": cid,
                    "message": "what is the current dollar in to inr",
                    "model": "qwen2.5:3b",
                    "use_tools": True,
                },
            )
            assert resp.status_code == 200
            events = [
                json.loads(line[6:])
                for line in resp.text.splitlines()
                if line.startswith("data: ")
            ]
            assert any(e["type"] == "tool_call" and e["tool"] == "web_search" for e in events)
            assert any(e["type"] == "tool_result" and "92.81" in e["output"] for e in events)
            tokens = "".join(e["content"] for e in events if e["type"] == "token")
            assert "92.81" in tokens


def test_uncertainty_auto_web_search_and_self_learning(temp_db, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    train_file = tmp_path / "self_train.jsonl"
    monkeypatch.setattr(self_learn, "SELF_TRAIN_PATH", train_file)

    assert looks_uncertain("I don't know that without real-time access.") is True
    assert looks_uncertain("Python lists are mutable sequences.") is False

    asyncio.run(
        self_learn.record_learned_example(
            "Who won the match?",
            "[1] Result snippet",
            "Team A won the match.",
            train_path=train_file,
        )
    )
    # Duplicate question must not be written twice
    asyncio.run(
        self_learn.record_learned_example(
            "who won the match?",
            "[1] Result snippet",
            "Team A won the match.",
            train_path=train_file,
        )
    )
    assert train_file.exists()
    lines = train_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    saved = json.loads(lines[0])
    assert saved["messages"][0]["content"] == "Who won the match?"

    with TestClient(app) as client:
        status = client.get("/api/self-learn/status").json()
        assert status["learned_examples"] == 1

        conv = client.post("/api/conversations").json()
        cid = conv["id"]

        call_count = 0

        async def fake_stream(messages, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                yield "I don't know the answer to that."
            else:
                assert "Xe" in messages[-1]["content"]
                yield "Updated answer from web."

        with (
            patch("app.agent.web_search", new=AsyncMock(return_value="[1] Xe\nSnippet: Live fact")),
            patch("app.agent.chat_stream", side_effect=fake_stream),
        ):
            resp = client.post(
                "/api/chat",
                json={"conversation_id": cid, "message": "Tell me an obscure fact", "model": "qwen2.5:3b"},
            )
            assert resp.status_code == 200
            events = [json.loads(l[6:]) for l in resp.text.splitlines() if l.startswith("data: ")]
            assert any(e["type"] == "tool_call" and e["tool"] == "web_search" for e in events)
            tokens = "".join(e["content"] for e in events if e["type"] == "token")
            assert "Updated answer from web." in tokens


def test_code_generation_streams_without_buffering(temp_db):
    with TestClient(app) as client:
        conv = client.post("/api/conversations").json()
        cid = conv["id"]

        async def fake_code_stream(*args, **kwargs):
            for tok in ["```python\n", "def fib(n):\n", "    return n\n", "```"]:
                yield tok

        with patch("app.agent.chat_stream", side_effect=fake_code_stream):
            resp = client.post(
                "/api/chat",
                json={"conversation_id": cid, "message": "write a python function for fib", "model": "qwen2.5:3b"},
            )
            assert resp.status_code == 200
            events = [json.loads(l[6:]) for l in resp.text.splitlines() if l.startswith("data: ")]
            token_events = [e for e in events if e["type"] == "token"]
            assert len(token_events) > 1
            assert "".join(e["content"] for e in token_events).startswith("```python")


def test_upload_and_chat_streaming(temp_db):
    with TestClient(app) as client:
        r_empty = client.post("/api/upload", files={"file": ("empty.txt", b"", "text/plain")})
        assert r_empty.status_code == 400

        with patch("app.rag.embed_text", new=AsyncMock(return_value=[0.1, 0.2, 0.3])):
            r_ok = client.post(
                "/api/upload",
                files={"file": ("doc.txt", b"FastAPI is fast and clean.", "text/plain")},
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["chunks_indexed"] == 1

        conv = client.post("/api/conversations").json()
        cid = conv["id"]

        async def fake_stream(*args, **kwargs):
            for tok in ["Hello ", "from ", "agent!"]:
                yield tok

        with patch("app.agent.chat_stream", side_effect=fake_stream):
            resp = client.post(
                "/api/chat",
                json={"conversation_id": cid, "message": "Hi", "model": "qwen2.5:3b", "use_tools": True},
            )
            assert resp.status_code == 200
            events = [
                json.loads(line[6:])
                for line in resp.text.splitlines()
                if line.startswith("data: ")
            ]
            tokens = "".join(e["content"] for e in events if e["type"] == "token")
            assert tokens == "Hello from agent!"
            assert events[-1]["type"] == "done"

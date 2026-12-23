"""SQLite persistence for conversations, messages, and RAG vector chunks."""

from __future__ import annotations

import json
import sqlite3
from typing import Any
import uuid
import numpy as np

from .config import DB_PATH


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS doc_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding TEXT NOT NULL
            );
            """
        )


def create_conversation(title: str = "New Chat") -> dict[str, Any]:
    conv_id = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", (conv_id, title))
        row = conn.execute("SELECT id, title, created_at FROM conversations WHERE id = ?", (conv_id,)).fetchone()
    return dict(row)


def list_conversations() -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, title, created_at FROM conversations ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def update_conversation_title(conv_id: str, title: str) -> None:
    with _connect() as conn:
        conn.execute("UPDATE conversations SET title = ? WHERE id = ?", (title[:80], conv_id))


def delete_conversation(conv_id: str) -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
        conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))


def add_message(conv_id: str, role: str, content: str) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content) VALUES (?, ?, ?)",
            (conv_id, role, content),
        )


def get_messages(conv_id: str, limit: int = 50) -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT role, content, created_at FROM messages
            WHERE conversation_id = ?
            ORDER BY id DESC LIMIT ?
            """,
            (conv_id, limit),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def store_doc_chunks(source: str, chunks: list[str], embeddings: list[list[float]]) -> int:
    with _connect() as conn:
        for chunk, emb in zip(chunks, embeddings):
            conn.execute(
                "INSERT INTO doc_chunks (source, content, embedding) VALUES (?, ?, ?)",
                (source, chunk, json.dumps(emb)),
            )
    return len(chunks)


def search_doc_chunks(query_emb: list[float], top_k: int = 4) -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute("SELECT source, content, embedding FROM doc_chunks").fetchall()
    if not rows:
        return []

    q = np.array(query_emb, dtype=np.float32)
    q_norm = np.linalg.norm(q) + 1e-8
    scored: list[tuple[float, dict[str, Any]]] = []
    for r in rows:
        v = np.array(json.loads(r["embedding"]), dtype=np.float32)
        score = float(np.dot(q, v) / (q_norm * (np.linalg.norm(v) + 1e-8)))
        scored.append((score, {"source": r["source"], "content": r["content"], "score": score}))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:top_k]]

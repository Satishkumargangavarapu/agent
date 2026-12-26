"""SQLite persistence for conversations, messages, summaries, and per-chat RAG chunks."""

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
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_db() -> None:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                friend_mode INTEGER NOT NULL DEFAULT 0,
                roast_level TEXT NOT NULL DEFAULT 'gentle',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources TEXT NOT NULL DEFAULT '[]',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS doc_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL,
                content_hash TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL,
                embedding TEXT NOT NULL
            );
            """
        )
        # Safe migrations for pre-existing databases
        _ensure_column(conn, "conversations", "summary", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "conversations", "friend_mode", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "conversations", "roast_level", "TEXT NOT NULL DEFAULT 'gentle'")
        _ensure_column(conn, "messages", "sources", "TEXT NOT NULL DEFAULT '[]'")
        _ensure_column(conn, "doc_chunks", "conversation_id", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "doc_chunks", "content_hash", "TEXT NOT NULL DEFAULT ''")


def _row_to_conv(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["friend_mode"] = bool(d.get("friend_mode", 0))
    level = d.get("roast_level") or "gentle"
    d["roast_level"] = level if level in {"off", "gentle", "savage"} else "gentle"
    return d


def create_conversation(
    title: str = "New Chat",
    friend_mode: bool = False,
    roast_level: str = "gentle",
) -> dict[str, Any]:
    conv_id = str(uuid.uuid4())
    level = roast_level if roast_level in {"off", "gentle", "savage"} else "gentle"
    with _connect() as conn:
        conn.execute(
            "INSERT INTO conversations (id, title, friend_mode, roast_level) VALUES (?, ?, ?, ?)",
            (conv_id, title, 1 if friend_mode else 0, level),
        )
        row = conn.execute(
            "SELECT id, title, summary, friend_mode, roast_level, created_at FROM conversations WHERE id = ?",
            (conv_id,),
        ).fetchone()
    return _row_to_conv(row)


def get_conversation(conv_id: str) -> dict[str, Any] | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, title, summary, friend_mode, roast_level, created_at FROM conversations WHERE id = ?",
            (conv_id,),
        ).fetchone()
    return _row_to_conv(row) if row else None


def list_conversations(search: str = "") -> list[dict[str, Any]]:
    q = search.strip()
    with _connect() as conn:
        if q:
            rows = conn.execute(
                """
                SELECT DISTINCT c.id, c.title, c.summary, c.friend_mode, c.roast_level, c.created_at
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.title LIKE ? OR m.content LIKE ?
                ORDER BY c.created_at DESC
                """,
                (f"%{q}%", f"%{q}%"),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, title, summary, friend_mode, roast_level, created_at FROM conversations ORDER BY created_at DESC"
            ).fetchall()
    return [_row_to_conv(r) for r in rows]


def update_conversation_settings(
    conv_id: str,
    friend_mode: bool | None = None,
    roast_level: str | None = None,
) -> dict[str, Any] | None:
    updates: list[str] = []
    params: list[Any] = []
    if friend_mode is not None:
        updates.append("friend_mode = ?")
        params.append(1 if friend_mode else 0)
    if roast_level is not None and roast_level in {"off", "gentle", "savage"}:
        updates.append("roast_level = ?")
        params.append(roast_level)
    if updates:
        params.append(conv_id)
        with _connect() as conn:
            conn.execute(f"UPDATE conversations SET {', '.join(updates)} WHERE id = ?", params)
    return get_conversation(conv_id)


def update_conversation_title(conv_id: str, title: str) -> None:
    clean = title.strip()[:80] or "New Chat"
    with _connect() as conn:
        conn.execute("UPDATE conversations SET title = ? WHERE id = ?", (clean, conv_id))


def update_conversation_summary(conv_id: str, summary: str) -> None:
    with _connect() as conn:
        conn.execute("UPDATE conversations SET summary = ? WHERE id = ?", (summary[:1500], conv_id))


def delete_conversation(conv_id: str) -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
        conn.execute("DELETE FROM doc_chunks WHERE conversation_id = ?", (conv_id,))
        conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))


def add_message(
    conv_id: str,
    role: str,
    content: str,
    sources: list[dict[str, str]] | None = None,
) -> int:
    sources_json = json.dumps(sources or [])
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO messages (conversation_id, role, content, sources) VALUES (?, ?, ?, ?)",
            (conv_id, role, content, sources_json),
        )
        return int(cur.lastrowid or 0)


def get_messages(conv_id: str, limit: int = 50) -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT id, role, content, sources, created_at FROM messages
            WHERE conversation_id = ?
            ORDER BY id DESC LIMIT ?
            """,
            (conv_id, limit),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in reversed(rows):
        d = dict(r)
        try:
            d["sources"] = json.loads(d.get("sources") or "[]")
        except Exception:
            d["sources"] = []
        out.append(d)
    return out


def delete_messages_from(conv_id: str, message_id: int) -> int:
    """Delete a message and every message after it (used for edit & regenerate)."""
    with _connect() as conn:
        cur = conn.execute(
            "DELETE FROM messages WHERE conversation_id = ? AND id >= ?",
            (conv_id, message_id),
        )
        return cur.rowcount


def has_doc_hash(conversation_id: str, content_hash: str) -> bool:
    if not content_hash:
        return False
    with _connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM doc_chunks WHERE conversation_id = ? AND content_hash = ? LIMIT 1",
            (conversation_id, content_hash),
        ).fetchone()
    return row is not None


def store_doc_chunks(
    source: str,
    chunks: list[str],
    embeddings: list[list[float]],
    conversation_id: str = "",
    content_hash: str = "",
) -> int:
    with _connect() as conn:
        for chunk, emb in zip(chunks, embeddings):
            conn.execute(
                "INSERT INTO doc_chunks (conversation_id, source, content_hash, content, embedding) VALUES (?, ?, ?, ?, ?)",
                (conversation_id, source, content_hash, chunk, json.dumps(emb)),
            )
    return len(chunks)


def list_chat_docs(conversation_id: str) -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT source, COUNT(*) as chunks
            FROM doc_chunks
            WHERE conversation_id = ?
            GROUP BY source
            ORDER BY source
            """,
            (conversation_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def search_doc_chunks(
    query_emb: list[float],
    top_k: int = 4,
    conversation_id: str = "",
) -> list[dict[str, Any]]:
    with _connect() as conn:
        if conversation_id:
            rows = conn.execute(
                "SELECT source, content, embedding FROM doc_chunks WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchall()
        else:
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

"""Lightweight local RAG: PDF/text chunking + Ollama embeddings + SQLite/NumPy search."""

from __future__ import annotations

import io
# pyrefly: ignore [missing-import]
from pypdf import PdfReader

from .llm_client import embed_text
from .memory import search_doc_chunks, store_doc_chunks


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 100) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunks.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def extract_text_from_bytes(filename: str, raw: bytes) -> str:
    if filename.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return raw.decode("utf-8", errors="ignore")


async def ingest_document(filename: str, raw: bytes) -> int:
    text = extract_text_from_bytes(filename, raw)
    chunks = chunk_text(text)
    if not chunks:
        return 0
    embeddings = [await embed_text(c) for c in chunks]
    return store_doc_chunks(filename, chunks, embeddings)


async def search_docs(query: str, top_k: int = 4) -> str:
    try:
        q_emb = await embed_text(query)
        hits = search_doc_chunks(q_emb, top_k=top_k)
        if not hits:
            return "No uploaded documents matched the query."
        return "\n\n".join(
            f"[Source: {h['source']} | Score: {h['score']:.2f}]\n{h['content']}" for h in hits
        )
    except Exception as exc:
        return f"Document search error: {exc}"

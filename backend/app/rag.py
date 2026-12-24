"""Per-chat local RAG: PDF/DOCX/CSV/TXT extraction, chunking, embeddings, and vector search."""

from __future__ import annotations

import csv
import io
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
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if lower.endswith(".docx"):
        from docx import Document

        doc = Document(io.BytesIO(raw))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                vals = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if vals:
                    parts.append(" | ".join(vals))
        return "\n".join(parts)
    if lower.endswith(".csv"):
        decoded = raw.decode("utf-8", errors="ignore")
        reader = csv.reader(io.StringIO(decoded))
        rows = [", ".join(cell.strip() for cell in r) for r in reader if any(c.strip() for c in r)]
        return "\n".join(rows)
    return raw.decode("utf-8", errors="ignore")


async def ingest_document(filename: str, raw: bytes, conversation_id: str = "") -> int:
    text = extract_text_from_bytes(filename, raw)
    chunks = chunk_text(text)
    if not chunks:
        return 0
    embeddings = [await embed_text(c) for c in chunks]
    return store_doc_chunks(filename, chunks, embeddings, conversation_id=conversation_id)


async def search_docs(query: str, top_k: int = 4, conversation_id: str = "") -> str:
    try:
        q_emb = await embed_text(query)
        hits = search_doc_chunks(q_emb, top_k=top_k, conversation_id=conversation_id)
        if not hits:
            return "No uploaded documents in this chat matched the query."
        return "\n\n".join(
            f"[Source: {h['source']} | Score: {h['score']:.2f}]\n{h['content']}" for h in hits
        )
    except Exception as exc:
        return f"Document search error: {exc}"

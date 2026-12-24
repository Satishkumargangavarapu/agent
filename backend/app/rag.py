"""Per-chat local RAG: PDF/DOCX/CSV/TXT extraction, chunking, embeddings, and vector search."""

from __future__ import annotations

import csv
import hashlib
import io
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .llm_client import embed_text
from .memory import has_doc_hash, search_doc_chunks, store_doc_chunks

ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".csv"}


def _is_binary_bytes(raw: bytes) -> bool:
    if b"\x00" in raw[:8192]:
        return True
    sample = raw[:4096]
    if not sample:
        return False
    try:
        sample.decode("utf-8")
        return False
    except UnicodeDecodeError:
        return True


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
    ext = "." + lower.rsplit(".", 1)[-1] if "." in lower else ""
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: PDF, DOCX, CSV, TXT, MD.")

    if lower.endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(raw))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except (PdfReadError, Exception) as exc:
            raise ValueError(f"Corrupt or unreadable PDF file: {exc}") from exc
    if lower.endswith(".docx"):
        from docx import Document

        try:
            doc = Document(io.BytesIO(raw))
        except Exception as exc:
            raise ValueError(f"Corrupt or unreadable DOCX file: {exc}") from exc
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                vals = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if vals:
                    parts.append(" | ".join(vals))
        return "\n".join(parts)
    if _is_binary_bytes(raw):
        raise ValueError("Binary file detected posing as text; upload rejected.")
    if lower.endswith(".csv"):
        decoded = raw.decode("utf-8", errors="ignore")
        reader = csv.reader(io.StringIO(decoded))
        rows = [", ".join(cell.strip() for cell in r) for r in reader if any(c.strip() for c in r)]
        return "\n".join(rows)
    return raw.decode("utf-8", errors="ignore")


async def ingest_document(filename: str, raw: bytes, conversation_id: str = "") -> int:
    content_hash = hashlib.sha256(raw).hexdigest()
    if has_doc_hash(conversation_id, content_hash):
        return -1  # sentinel meaning duplicate within this chat
    text = extract_text_from_bytes(filename, raw)
    chunks = chunk_text(text)
    if not chunks:
        return 0
    embeddings = [await embed_text(c) for c in chunks]
    return store_doc_chunks(
        filename,
        chunks,
        embeddings,
        conversation_id=conversation_id,
        content_hash=content_hash,
    )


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

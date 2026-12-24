"""Self-learning loop: saves deduplicated web-grounded Q&A without evicting the chat LLM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import AUTO_EMBED_LEARNED, DATA_DIR
from .llm_client import embed_text
from .memory import store_doc_chunks

SELF_TRAIN_PATH = DATA_DIR / "self_train.jsonl"


def _load_seen_questions(path: Path) -> set[str]:
    seen: set[str] = set()
    if not path.exists():
        return seen
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                q = obj.get("messages", [{}])[0].get("content", "").strip().lower()
                if q:
                    seen.add(q)
            except Exception:
                continue
    return seen


async def record_learned_example(
    question: str,
    search_results: str,
    answer: str,
    train_path: Path | None = None,
) -> None:
    """Persist a unique web-grounded Q&A pair for fine-tuning (and optional vector indexing)."""
    q_clean = question.strip()
    a_clean = answer.strip()
    if not q_clean or not a_clean:
        return

    target = train_path or SELF_TRAIN_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    # Deduplicate so self_train.jsonl stays clean and token-efficient
    if q_clean.lower() in _load_seen_questions(target):
        return

    record = {
        "messages": [
            {"role": "user", "content": q_clean},
            {"role": "assistant", "content": a_clean},
        ],
        "context": search_results[:900],
    }
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Only call nomic-embed-text when explicitly enabled so 8 GB RAM laptops never evict the chat LLM
    if AUTO_EMBED_LEARNED:
        try:
            fact_text = f"Question: {q_clean}\nAnswer: {a_clean}"
            emb = await embed_text(fact_text)
            if emb:
                store_doc_chunks("web_learned", [fact_text], [emb])
        except Exception:
            pass


def get_self_learn_status(train_path: Path | None = None) -> dict[str, Any]:
    target = train_path or SELF_TRAIN_PATH
    count = 0
    if target.exists():
        with target.open("r", encoding="utf-8") as f:
            count = sum(1 for line in f if line.strip())
    return {
        "learned_examples": count,
        "dataset_path": str(target),
        "auto_embed": AUTO_EMBED_LEARNED,
    }

"""Self-learning loop: records web-grounded Q&A into self_train.jsonl and local RAG memory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import DATA_DIR
from .llm_client import embed_text
from .memory import store_doc_chunks

SELF_TRAIN_PATH = DATA_DIR / "self_train.jsonl"


async def record_learned_example(
    question: str,
    search_results: str,
    answer: str,
    train_path: Path | None = None,
) -> None:
    """Persist a web-grounded Q&A pair for fine-tuning and instant RAG recall."""
    q_clean = question.strip()
    a_clean = answer.strip()
    if not q_clean or not a_clean:
        return

    target = train_path or SELF_TRAIN_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "messages": [
            {"role": "user", "content": q_clean},
            {"role": "assistant", "content": a_clean},
        ],
        "context": search_results[:1000],
    }
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Also index into local vector memory for instant recall without re-searching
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
    }

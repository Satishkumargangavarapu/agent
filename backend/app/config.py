"""Configuration for the local AI Agent backend (tuned for Intel i5-8250U + 8 GB RAM)."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "qwen2.5:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# CPU / Latency tuning for Intel i5-8250U (4 physical cores) + 8 GB RAM.
# num_ctx=2048 fits multi-turn history + full roadmaps/code without truncation;
# matching options on warmup avoids Ollama reloading the model on the first chat.
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "2560"))
OLLAMA_NUM_THREAD = int(os.getenv("OLLAMA_NUM_THREAD", "4"))
OLLAMA_MAX_TOKENS = int(os.getenv("OLLAMA_MAX_TOKENS", "1536"))
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")

# Optional cloud OpenAI-compatible endpoint
CLOUD_API_BASE = os.getenv("CLOUD_API_BASE", "")
CLOUD_API_KEY = os.getenv("CLOUD_API_KEY", "")
CLOUD_MODEL = os.getenv("CLOUD_MODEL", "")

DB_PATH = Path(os.getenv("DB_PATH", str(DATA_DIR / "agent.db")))
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "8"))
MAX_HISTORY_CHARS = int(os.getenv("MAX_HISTORY_CHARS", "4000"))

# Disabled by default on 8 GB RAM so nomic-embed-text doesn't evict the chat LLM from memory.
AUTO_EMBED_LEARNED = os.getenv("AUTO_EMBED_LEARNED", "0") == "1"

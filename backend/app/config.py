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
# num_ctx=3072 with MAX_INPUT_TOKEN_BUDGET=1600 leaves ~1472 tokens for full replies.
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "3072"))
OLLAMA_NUM_THREAD = int(os.getenv("OLLAMA_NUM_THREAD", "4"))
OLLAMA_MAX_TOKENS = int(os.getenv("OLLAMA_MAX_TOKENS", "1280"))
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
# Reserve: ~165 sys + <=850 user msg + <=180 summary + dynamic doc/web budget <= 1792 (3072 - 1280)
MAX_INPUT_TOKEN_BUDGET = int(os.getenv("MAX_INPUT_TOKEN_BUDGET", "1250"))
MAX_SUMMARY_TOKENS = int(os.getenv("MAX_SUMMARY_TOKENS", "180"))
MAX_TOOL_RESULT_TOKENS = int(os.getenv("MAX_TOOL_RESULT_TOKENS", "900"))
MAX_MESSAGE_TOKENS = int(os.getenv("MAX_MESSAGE_TOKENS", "850"))
MAX_MESSAGE_CHARS = int(os.getenv("MAX_MESSAGE_CHARS", "3000"))

# Optional cloud OpenAI-compatible endpoint (e.g. Groq, OpenRouter, Gemini OpenAI compat)
CLOUD_API_BASE = os.getenv("CLOUD_API_BASE", "")
CLOUD_API_KEY = os.getenv("CLOUD_API_KEY", "")
CLOUD_MODEL = os.getenv("CLOUD_MODEL", "")

DB_PATH = Path(os.getenv("DB_PATH", str(DATA_DIR / "agent.db")))
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "24"))
MAX_HISTORY_CHARS = int(os.getenv("MAX_HISTORY_CHARS", "6000"))

# Disabled by default on 8 GB RAM so nomic-embed-text doesn't evict the chat LLM from memory.
AUTO_EMBED_LEARNED = os.getenv("AUTO_EMBED_LEARNED", "0") == "1"

# Code execution is disabled by default. Enable ONLY with a real Docker container sandbox.
ENABLE_CODE_EXEC = os.getenv("ENABLE_CODE_EXEC", "0") == "1"
CODE_EXEC_IMAGE = os.getenv("CODE_EXEC_IMAGE", "python:3.12-alpine")

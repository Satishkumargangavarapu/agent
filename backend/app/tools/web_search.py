"""Low-latency live web search tool powered by ddgs with 5-minute TTL cache."""

from __future__ import annotations

import asyncio
import re
import time
from ddgs import DDGS

_FILLER_PREFIX = re.compile(
    r"^(?:what\s+is\s+(?:the\s+)?|tell\s+me\s+(?:the\s+)?|can\s+you\s+find\s+|please\s+)",
    re.IGNORECASE,
)
_SEARCH_CACHE: dict[str, tuple[float, str]] = {}
_CACHE_TTL_S = 300.0


def clean_search_query(query: str) -> str:
    """Strip conversational filler so search engines return relevant live facts."""
    cleaned = _FILLER_PREFIX.sub("", query.strip())
    cleaned = re.sub(r"\bin\s+to\b", "to", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ?.")
    return cleaned or query.strip()


def _search_sync(query: str, max_results: int = 3) -> str:
    q = clean_search_query(query)
    now = time.monotonic()
    cached = _SEARCH_CACHE.get(q)
    if cached and (now - cached[0]) < _CACHE_TTL_S:
        return cached[1]

    results = []
    for backend in ("bing,brave", "auto"):
        try:
            with DDGS(timeout=4) as ddgs:
                results = list(ddgs.text(q, max_results=max_results, backend=backend))
            if results:
                break
        except Exception:
            continue

    if not results:
        return "No web results found."
    lines = []
    for idx, r in enumerate(results, 1):
        title = r.get("title", "")
        href = r.get("href", "")
        body = r.get("body", "")
        lines.append(f"[{idx}] {title} ({href}): {body}")
    formatted = "\n".join(lines)
    _SEARCH_CACHE[q] = (now, formatted)
    return formatted


async def web_search(query: str, max_results: int = 3) -> str:
    try:
        return await asyncio.to_thread(_search_sync, query, max_results)
    except Exception as exc:
        return f"Web search failed: {exc}"

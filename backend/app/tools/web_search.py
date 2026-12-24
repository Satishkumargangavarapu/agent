"""Low-latency live web search tool: Brave-first, real clickable source URLs, and TTL cache."""

from __future__ import annotations

import asyncio
import re
import time
from urllib.parse import urlparse
from ddgs import DDGS

_FILLER_PREFIX = re.compile(
    r"^(?:(?:please|can\s+you|could\s+you|what\s+is(?:\s+the)?|tell\s+me(?:\s+the)?|find|search|check)\s+)+",
    re.IGNORECASE,
)
_SEARCH_CACHE: dict[str, tuple[float, tuple[str, list[dict[str, str]]]]] = {}
_CACHE_TTL_S = 300.0
_CACHE_MAX_SIZE = 128


def clean_search_query(query: str) -> str:
    """Strip conversational filler so search engines return relevant live facts."""
    cleaned = _FILLER_PREFIX.sub("", query.strip())
    cleaned = re.sub(r"\bin\s+to\b", "to", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ?.")
    return cleaned or query.strip()


def _format_source_label(href: str) -> str:
    """Return a short domain name instead of 250-char tracking/redirect URLs."""
    if not href or href.startswith("/go/"):
        return ""
    parsed = urlparse(href)
    host = parsed.netloc.removeprefix("www.")
    return host if host and len(host) <= 40 else ""


def _is_real_url(href: str) -> bool:
    if not href or href.startswith("/go/"):
        return False
    parsed = urlparse(href)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _search_structured_sync(query: str, max_results: int = 3) -> tuple[str, list[dict[str, str]]]:
    q = clean_search_query(query)
    now = time.monotonic()
    cached = _SEARCH_CACHE.get(q)
    if cached and (now - cached[0]) < _CACHE_TTL_S:
        return cached[1]

    results: list[dict] = []
    for backend in ("brave", "auto", "bing"):
        try:
            with DDGS(timeout=6) as ddgs:
                results = list(ddgs.text(q, max_results=max_results, backend=backend))
            if results:
                break
        except Exception:
            continue

    if not results:
        return "No web results found.", []

    lines: list[str] = []
    sources: list[dict[str, str]] = []
    for idx, r in enumerate(results[:max_results], 1):
        title = re.sub(r"\s+", " ", (r.get("title") or "")).strip()[:75]
        body = re.sub(r"\s+", " ", (r.get("body") or "")).strip()[:200]
        href = (r.get("href") or "").strip()
        domain = _format_source_label(href)
        header = f"[{idx}] {title} ({domain})" if domain else f"[{idx}] {title}"
        lines.append(f"{header}: {body}")
        if _is_real_url(href):
            sources.append({"title": title or domain, "url": href, "domain": domain or href})

    payload = ("\n".join(lines), sources)
    if len(_SEARCH_CACHE) >= _CACHE_MAX_SIZE:
        oldest_key = min(_SEARCH_CACHE, key=lambda k: _SEARCH_CACHE[k][0])
        _SEARCH_CACHE.pop(oldest_key, None)
    _SEARCH_CACHE[q] = (now, payload)
    return payload


def _search_sync(query: str, max_results: int = 3) -> str:
    text, _ = _search_structured_sync(query, max_results=max_results)
    return text


async def web_search_structured(query: str, max_results: int = 3) -> tuple[str, list[dict[str, str]]]:
    try:
        return await asyncio.to_thread(_search_structured_sync, query, max_results)
    except Exception as exc:
        return f"Web search failed: {exc}", []


async def web_search(query: str, max_results: int = 3) -> str:
    try:
        return await asyncio.to_thread(_search_sync, query, max_results)
    except Exception as exc:
        return f"Web search failed: {exc}"

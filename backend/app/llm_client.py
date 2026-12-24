"""Pooled, retrying async client for Ollama (CPU-tuned) and Cloud OpenAI APIs."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import json
import logging
from typing import AsyncIterator
import weakref
# pyrefly: ignore [missing-import]
import httpx

logger = logging.getLogger("app.llm_client")

from .config import (
    CLOUD_API_BASE,
    CLOUD_API_KEY,
    EMBED_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_MAX_TOKENS,
    OLLAMA_NUM_CTX,
    OLLAMA_NUM_THREAD,
)

_CLIENTS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = weakref.WeakKeyDictionary()
_EMBED_CACHE: OrderedDict[str, list[float]] = OrderedDict()
_EMBED_CACHE_MAX = 256


def _get_client() -> httpx.AsyncClient:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(120.0, connect=5.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
    client = _CLIENTS.get(loop)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(120.0, connect=5.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
        _CLIENTS[loop] = client
    return client


async def close_client() -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    client = _CLIENTS.pop(loop, None)
    if client is not None and not client.is_closed:
        await client.aclose()


async def list_local_models() -> list[str]:
    try:
        resp = await _get_client().get(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=4.0)
        resp.raise_for_status()
        data = resp.json()
        return [m["name"] for m in data.get("models", []) if "embed" not in m["name"]]
    except Exception:
        return []


async def chat_stream(
    messages: list[dict[str, str]],
    model: str,
    provider: str = "ollama",
    temperature: float = 0.5,
) -> AsyncIterator[str]:
    client = _get_client()

    if provider == "cloud" and CLOUD_API_BASE and CLOUD_API_KEY:
        url = f"{CLOUD_API_BASE.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {CLOUD_API_KEY}"}
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": OLLAMA_MAX_TOKENS,
            "stream": True,
        }
        async for attempt in _retry_iter():
            try:
                async with client.stream("POST", url, json=payload, headers=headers) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        chunk = line[5:].strip()
                        if chunk == "[DONE]":
                            return
                        try:
                            delta = json.loads(chunk)["choices"][0].get("delta", {}).get("content")
                            if delta:
                                yield delta
                        except Exception:
                            continue
                    return
            except httpx.HTTPError:
                if attempt == 2:
                    raise
                await asyncio.sleep(0.4 * (attempt + 1))
        return

    # Native Ollama /api/chat supports num_ctx, num_thread, keep_alive for lower latency on CPU
    url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": {
            "temperature": temperature,
            "num_ctx": OLLAMA_NUM_CTX,
            "num_thread": OLLAMA_NUM_THREAD,
            "num_predict": OLLAMA_MAX_TOKENS,
        },
    }
    for attempt in range(3):
        try:
            async with client.stream("POST", url, json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    content = obj.get("message", {}).get("content")
                    if content:
                        yield content
                    if obj.get("done"):
                        prompt_toks = obj.get("prompt_eval_count")
                        eval_toks = obj.get("eval_count")
                        logger.info(
                            "ollama model=%s prompt_tokens=%s completion_tokens=%s num_ctx=%s",
                            model,
                            prompt_toks,
                            eval_toks,
                            OLLAMA_NUM_CTX,
                        )
                        if isinstance(prompt_toks, int) and prompt_toks > (OLLAMA_NUM_CTX - OLLAMA_MAX_TOKENS):
                            logger.warning(
                                "ollama prompt_tokens=%s exceeds headroom (%s); output/context risk",
                                prompt_toks,
                                OLLAMA_NUM_CTX - OLLAMA_MAX_TOKENS,
                            )
                        return
                return
        except httpx.HTTPError:
            if attempt == 2:
                raise
            await asyncio.sleep(0.4 * (attempt + 1))


async def _retry_iter():
    for attempt in range(3):
        yield attempt


async def embed_text(text: str) -> list[float]:
    if text in _EMBED_CACHE:
        _EMBED_CACHE.move_to_end(text)
        return _EMBED_CACHE[text]

    client = _get_client()
    for attempt in range(3):
        try:
            resp = await client.post(
                f"{OLLAMA_BASE_URL.rstrip('/')}/api/embeddings",
                json={"model": EMBED_MODEL, "prompt": text, "keep_alive": OLLAMA_KEEP_ALIVE},
                timeout=30.0,
            )
            resp.raise_for_status()
            emb = resp.json()["embedding"]
            _EMBED_CACHE[text] = emb
            if len(_EMBED_CACHE) > _EMBED_CACHE_MAX:
                _EMBED_CACHE.popitem(last=False)
            return emb
        except httpx.HTTPError:
            if attempt == 2:
                raise
            await asyncio.sleep(0.3 * (attempt + 1))
    return []

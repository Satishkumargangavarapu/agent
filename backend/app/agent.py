"""Low-latency ReAct Agent loop with automatic live web-search routing."""

from __future__ import annotations

import asyncio
from datetime import datetime
import json
import re
from typing import Any, AsyncIterator

from .config import MAX_HISTORY_CHARS, MAX_HISTORY_MESSAGES
from .llm_client import chat_stream
from .memory import add_message, get_messages, update_conversation_title
from .rag import search_docs
from .self_learn import record_learned_example
from .tools.code_exec import run_python
from .tools.web_search import clean_search_query, web_search

# Compact prompt saves ~40% system tokens on every turn
SYSTEM_PROMPT = (
    "You are a concise, accurate AI assistant.\n"
    "Tools:\n"
    "- web_search(query): live web lookup\n"
    "- run_python(code): math/data Python execution\n"
    "- search_docs(query): search user-uploaded docs\n"
    "Only when a tool is needed, reply ONLY with:\n"
    '```tool\n{"tool": "<name>", "input": "<arg>"}\n```\n'
    "Otherwise answer directly in Markdown."
)

TOOL_PATTERN = re.compile(r"```(?:tool|json)?\s*(\{.*?\})\s*```", re.DOTALL)
LIVE_INTENT_PATTERN = re.compile(
    r"\b("
    r"current|currently|today|now|latest|live|recent|recently|real[- ]?time|"
    r"price|rate|exchange|dollar|usd|inr|eur|gbp|rupee|bitcoin|btc|eth|stock|"
    r"weather|forecast|news|score|standings|election|president|ceo|version|"
    r"2025|2026|2027"
    r")\b",
    re.IGNORECASE,
)
UNCERTAINTY_PATTERN = re.compile(
    r"\b("
    r"i don'?t know|i do not know|not sure|no access to real[- ]?time|"
    r"knowledge cutoff|cannot verify|can'?t verify|unable to check|"
    r"don'?t have (?:current|live|real[- ]?time|up-to-date) (?:data|information|access)"
    r")\b",
    re.IGNORECASE,
)


def needs_live_web_search(text: str) -> bool:
    """Detect queries that require real-time web data instead of stale model weights."""
    return bool(LIVE_INTENT_PATTERN.search(text))


def looks_uncertain(text: str) -> bool:
    """Detect when the LLM admits it doesn't know so we can auto-fallback to web_search."""
    return bool(UNCERTAINTY_PATTERN.search(text))


def _trim_history(history: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Keep recent turns within MAX_HISTORY_CHARS so prefill stays fast and tokens aren't wasted."""
    trimmed: list[dict[str, str]] = []
    total_chars = 0
    for msg in reversed(history[-MAX_HISTORY_MESSAGES:]):
        content = msg["content"]
        if total_chars + len(content) > MAX_HISTORY_CHARS and trimmed:
            break
        trimmed.append({"role": msg["role"], "content": content})
        total_chars += len(content)
    trimmed.reverse()
    return trimmed


def _extract_tool_call(text: str) -> dict[str, Any] | None:
    match = TOOL_PATTERN.search(text)
    candidate = match.group(1) if match else text.strip()
    if not (candidate.startswith("{") and candidate.endswith("}")):
        return None
    cleaned = re.sub(r",\s*}", "}", candidate)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict) and obj.get("tool") in {"web_search", "run_python", "search_docs"} and "input" in obj:
            return obj
    except Exception:
        return None
    return None


async def _execute_tool(name: str, tool_input: str) -> str:
    try:
        if name == "web_search":
            return await web_search(tool_input)
        if name == "run_python":
            return await run_python(tool_input)
        if name == "search_docs":
            return await search_docs(tool_input)
        return f"Unknown tool: {name}"
    except Exception as exc:
        return f"Tool '{name}' failed: {exc}"


async def run_agent_stream(
    conv_id: str,
    user_message: str,
    model: str,
    provider: str = "ollama",
    use_tools: bool = True,
) -> AsyncIterator[dict[str, Any]]:
    history = get_messages(conv_id, limit=MAX_HISTORY_MESSAGES)
    is_first_turn = len(history) == 0

    add_message(conv_id, "user", user_message)
    if is_first_turn:
        update_conversation_title(conv_id, user_message.strip()[:50] or "New Chat")

    # Auto-route live/current queries straight to web_search so small models don't hallucinate stale facts
    if use_tools and needs_live_web_search(user_message):
        query = clean_search_query(user_message)
        yield {"type": "tool_call", "tool": "web_search", "input": query}
        search_results = await _execute_tool("web_search", query)
        yield {"type": "tool_result", "tool": "web_search", "output": search_results[:600]}

        today = datetime.now().strftime("%Y-%m-%d")
        grounded_messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": f"Date: {today}. Answer concisely using ONLY these live search results:",
            },
            {
                "role": "user",
                "content": f"Q: {user_message}\nResults:\n{search_results[:950]}",
            },
        ]
        full_chunks: list[str] = []
        async for token in chat_stream(grounded_messages, model=model, provider=provider, temperature=0.2):
            full_chunks.append(token)
            yield {"type": "token", "content": token}
        final_answer = "".join(full_chunks)
        add_message(conv_id, "assistant", final_answer)
        asyncio.create_task(record_learned_example(user_message, search_results, final_answer))
        yield {"type": "done"}
        return

    sys_prompt = SYSTEM_PROMPT if use_tools else "You are a concise, accurate AI assistant. Answer in Markdown."
    messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    messages.extend(_trim_history(history))
    messages.append({"role": "user", "content": user_message})

    max_tool_steps = 3 if use_tools else 0

    for _ in range(max_tool_steps + 1):
        prefix_buf = ""
        decided_direct = not use_tools
        full_chunks = []

        async for token in chat_stream(messages, model=model, provider=provider):
            full_chunks.append(token)
            if decided_direct:
                yield {"type": "token", "content": token}
                continue

            prefix_buf += token
            stripped = prefix_buf.lstrip()
            if stripped and not (stripped.startswith("`") or stripped.startswith("{")):
                decided_direct = True
                yield {"type": "token", "content": prefix_buf}
                prefix_buf = ""

        full_text = "".join(full_chunks)
        if decided_direct:
            # If the LLM admitted it doesn't know and tools are enabled, auto-run web_search & self-learn
            if use_tools and looks_uncertain(full_text):
                query = clean_search_query(user_message)
                yield {"type": "tool_call", "tool": "web_search", "input": query}
                search_results = await _execute_tool("web_search", query)
                yield {"type": "tool_result", "tool": "web_search", "output": search_results[:600]}

                today = datetime.now().strftime("%Y-%m-%d")
                retry_msgs = [
                    {
                        "role": "system",
                        "content": (
                            f"Today's date is {today}. Answer accurately using ONLY these live web search results."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Question: {user_message}\n\nLive Web Search Results:\n{search_results[:2200]}",
                    },
                ]
                retry_chunks: list[str] = []
                yield {"type": "token", "content": "\n\n---\n**Updated with live web search:**\n"}
                async for token in chat_stream(retry_msgs, model=model, provider=provider, temperature=0.2):
                    retry_chunks.append(token)
                    yield {"type": "token", "content": token}
                learned_answer = "".join(retry_chunks)
                add_message(conv_id, "assistant", learned_answer)
                asyncio.create_task(record_learned_example(user_message, search_results, learned_answer))
                yield {"type": "done"}
                return

            add_message(conv_id, "assistant", full_text)
            yield {"type": "done"}
            return

        call = _extract_tool_call(full_text)
        if not call:
            add_message(conv_id, "assistant", full_text)
            yield {"type": "token", "content": prefix_buf}
            yield {"type": "done"}
            return

        tool_name = str(call["tool"])
        tool_input = str(call["input"])
        yield {"type": "tool_call", "tool": tool_name, "input": tool_input}

        result = await _execute_tool(tool_name, tool_input)
        yield {"type": "tool_result", "tool": tool_name, "output": result[:600]}

        messages.append({"role": "assistant", "content": full_text})
        messages.append({"role": "user", "content": f"[Tool {tool_name}]:\n{result[:1500]}"})

    yield {"type": "done"}

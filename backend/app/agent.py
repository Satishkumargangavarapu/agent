"""Low-latency ReAct Agent loop with automatic web-search routing and clean history."""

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

SYSTEM_PROMPT = (
    "You are a clear, patient, expert AI tutor and assistant.\n"
    "Response style:\n"
    "1. Start with a direct summary answer.\n"
    "2. Explain step by step using short Markdown headings (###) and bullet points.\n"
    "3. Include a simple example or analogy so a beginner can understand.\n"
    "4. For code, give complete commented code, then briefly explain how it works and show sample output.\n"
    "Tools: web_search(query), run_python(code), search_docs(query).\n"
    'If a tool is needed, reply ONLY:\n```tool\n{"tool":"<name>","input":"<arg>"}\n```'
)

TOOL_PATTERN = re.compile(r"```(?:tool|json)?\s*(\{.*?\})\s*```", re.DOTALL)
LIVE_INTENT_PATTERN = re.compile(
    r"\b("
    r"search|look\s*up|google|find\s+online|check\s+web|web\s+search|"
    r"current|currently|today|now|latest|live|recent|recently|real[- ]?time|"
    r"price|rate|exchange|dollar|usd|inr|eur|gbp|rupee|bitcoin|btc|eth|stock|"
    r"weather|forecast|news|score|standings|election|president|ceo|version|"
    r"who\s+is|who\s+won|what\s+happened|2025|2026|2027"
    r")\b",
    re.IGNORECASE,
)
CODE_INTENT_PATTERN = re.compile(
    r"\b(write|generate|create|code|function|script|program|algorithm|fix|debug|refactor)\b",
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

# Hold strong references to background self-learn tasks so Python doesn't GC them mid-run
_BG_TASKS: set[asyncio.Task[Any]] = set()


def _schedule_learn(question: str, search_results: str, answer: str) -> None:
    task = asyncio.create_task(record_learned_example(question, search_results, answer))
    _BG_TASKS.add(task)
    task.add_done_callback(_BG_TASKS.discard)


def needs_live_web_search(text: str) -> bool:
    """Detect queries that require real-time web data instead of stale model weights."""
    if CODE_INTENT_PATTERN.search(text) and not re.search(
        r"\b(search|current|today|latest|live|price|rate|news|2025|2026|2027)\b", text, re.IGNORECASE
    ):
        return False
    return bool(LIVE_INTENT_PATTERN.search(text))


def _could_be_tool_prefix(stripped: str) -> bool:
    """Only buffer if the output prefix could still be ```tool or {"tool" — never buffer ```python/code."""
    for target in ("```tool", '{"tool"'):
        if len(stripped) <= len(target):
            if target.startswith(stripped):
                return True
        elif stripped.startswith(target):
            return True
    return False


def looks_uncertain(text: str) -> bool:
    """Detect when the LLM admits it doesn't know so we can auto-fallback to web_search."""
    return bool(UNCERTAINTY_PATTERN.search(text))


def _trim_history(history: list[dict[str, Any]], max_msgs: int = MAX_HISTORY_MESSAGES) -> list[dict[str, str]]:
    """Keep recent turns within MAX_HISTORY_CHARS and drop orphan consecutive user messages."""
    cleaned: list[dict[str, str]] = []
    for msg in history:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if not content or role not in {"user", "assistant"}:
            continue
        # Merge/replace orphan consecutive user turns (e.g. from an aborted stream)
        if cleaned and cleaned[-1]["role"] == role == "user":
            cleaned[-1] = {"role": role, "content": content}
        else:
            cleaned.append({"role": role, "content": content})

    # Ensure history doesn't end with an unanswered user turn right before we append the new one
    if cleaned and cleaned[-1]["role"] == "user":
        cleaned.pop()

    trimmed: list[dict[str, str]] = []
    total_chars = 0
    for msg in reversed(cleaned[-max_msgs:]):
        if total_chars + len(msg["content"]) > MAX_HISTORY_CHARS and trimmed:
            break
        trimmed.append(msg)
        total_chars += len(msg["content"])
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


async def _stream_grounded_web_answer(
    conv_id: str,
    user_message: str,
    history: list[dict[str, Any]],
    model: str,
    provider: str,
    emit_divider: bool = False,
) -> AsyncIterator[dict[str, Any]]:
    query = clean_search_query(user_message)
    yield {"type": "tool_call", "tool": "web_search", "input": query}
    search_results = await _execute_tool("web_search", query)
    yield {"type": "tool_result", "tool": "web_search", "output": search_results[:500]}

    today = datetime.now().strftime("%Y-%m-%d")
    # Reuse the same SYSTEM_PROMPT prefix so Ollama keeps the KV cache warm across turns
    grounded_messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Date: {today}. Answer using ONLY these live search results. "
                "Format cleanly: (1) Direct Answer with exact figure/fact, "
                "(2) Source Summary bullets with dates if shown, (3) Quick Note for context.\n\n"
                f"{search_results[:850]}\n\nQuestion: {user_message}"
            ),
        },
    ]

    if emit_divider:
        yield {"type": "token", "content": "\n\n---\n**Updated with live web search:**\n"}

    chunks: list[str] = []
    async for token in chat_stream(grounded_messages, model=model, provider=provider, temperature=0.2):
        chunks.append(token)
        yield {"type": "token", "content": token}

    final_answer = "".join(chunks).strip()
    if final_answer:
        add_message(conv_id, "assistant", final_answer)
        if not search_results.startswith(("Web search failed", "No web results found")):
            _schedule_learn(user_message, search_results, final_answer)
    yield {"type": "done"}


async def run_agent_stream(
    conv_id: str,
    user_message: str,
    model: str,
    provider: str = "ollama",
    use_tools: bool = True,
    force_web_search: bool = False,
) -> AsyncIterator[dict[str, Any]]:
    history = get_messages(conv_id, limit=MAX_HISTORY_MESSAGES)
    is_first_turn = len(history) == 0

    add_message(conv_id, "user", user_message)
    if is_first_turn:
        update_conversation_title(conv_id, user_message.strip()[:50] or "New Chat")

    if use_tools and (force_web_search or needs_live_web_search(user_message)):
        async for evt in _stream_grounded_web_answer(conv_id, user_message, history, model, provider):
            yield evt
        return

    sys_prompt = SYSTEM_PROMPT if use_tools else "You are a helpful, accurate AI assistant. Answer in Markdown."
    messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    messages.extend(_trim_history(history))
    messages.append({"role": "user", "content": user_message})

    max_tool_steps = 3 if use_tools else 0

    for _ in range(max_tool_steps + 1):
        prefix_buf = ""
        decided_direct = not use_tools
        full_chunks: list[str] = []

        async for token in chat_stream(messages, model=model, provider=provider):
            full_chunks.append(token)
            if decided_direct:
                yield {"type": "token", "content": token}
                continue

            prefix_buf += token
            stripped = prefix_buf.lstrip()
            if stripped and not _could_be_tool_prefix(stripped):
                decided_direct = True
                yield {"type": "token", "content": prefix_buf}
                prefix_buf = ""

        full_text = "".join(full_chunks)
        if decided_direct:
            if use_tools and looks_uncertain(full_text):
                async for evt in _stream_grounded_web_answer(
                    conv_id, user_message, history, model, provider, emit_divider=True
                ):
                    yield evt
                return

            if full_text.strip():
                add_message(conv_id, "assistant", full_text)
            yield {"type": "done"}
            return

        call = _extract_tool_call(full_text)
        if not call:
            if full_text.strip():
                add_message(conv_id, "assistant", full_text)
            if prefix_buf:
                yield {"type": "token", "content": prefix_buf}
            yield {"type": "done"}
            return

        tool_name = str(call["tool"])
        tool_input = str(call["input"])
        yield {"type": "tool_call", "tool": tool_name, "input": tool_input}

        result = await _execute_tool(tool_name, tool_input)
        yield {"type": "tool_result", "tool": tool_name, "output": result[:500]}

        messages.append({"role": "assistant", "content": full_text})
        messages.append({"role": "user", "content": f"[Tool {tool_name}]:\n{result[:1400]}"})

    yield {"type": "done"}

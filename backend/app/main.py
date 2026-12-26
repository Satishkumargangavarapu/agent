"""FastAPI server for the local AI Agent platform."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from typing import AsyncIterator, Literal
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from .agent import estimate_tokens, run_agent_stream
from .config import (
    CLOUD_API_BASE,
    CLOUD_MODEL,
    DEFAULT_MODEL,
    MAX_MESSAGE_CHARS,
    MAX_MESSAGE_TOKENS,
    OLLAMA_BASE_URL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_NUM_CTX,
    OLLAMA_NUM_THREAD,
)
from .llm_client import _get_client, close_client, list_local_models
from .memory import (
    create_conversation,
    delete_conversation,
    delete_messages_from,
    get_conversation,
    get_messages,
    init_db,
    list_chat_docs,
    list_conversations,
    update_conversation_settings,
    update_conversation_title,
)
from .rag import ingest_document
from .self_learn import get_self_learn_status
from .tools.code_exec import is_sandbox_available, run_python


async def _warmup_ollama() -> None:
    try:
        await _get_client().post(
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat",
            json={
                "model": DEFAULT_MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "options": {
                    "num_ctx": OLLAMA_NUM_CTX,
                    "num_thread": OLLAMA_NUM_THREAD,
                    "num_predict": 1,
                },
            },
            timeout=25.0,
        )
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    warm_task = asyncio.create_task(_warmup_ollama())
    try:
        yield
    finally:
        warm_task.cancel()
        await close_client()


init_db()
app = FastAPI(title="Divya Srii", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    conversation_id: str
    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)
    model: str = DEFAULT_MODEL
    provider: str = "ollama"
    use_tools: bool = True
    force_web_search: bool = False
    auto_approve_code: bool = False
    friend_mode: bool | None = None
    roast_level: Literal["off", "gentle", "savage"] | None = None

    @field_validator("message")
    @classmethod
    def reject_blank_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message must not be empty or whitespace-only.")
        toks = estimate_tokens(value)
        if toks > MAX_MESSAGE_TOKENS:
            raise ValueError(f"Message too long (~{toks} tokens; maximum is {MAX_MESSAGE_TOKENS} tokens).")
        return value


class ConversationSettingsRequest(BaseModel):
    friend_mode: bool | None = None
    roast_level: Literal["off", "gentle", "savage"] | None = None


class RenameRequest(BaseModel):
    title: str


class TruncateRequest(BaseModel):
    from_message_id: int


class RunPythonRequest(BaseModel):
    code: str


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/self-learn/status")
async def self_learn_status() -> dict[str, object]:
    return get_self_learn_status()


@app.get("/api/models")
async def models() -> dict[str, object]:
    local = await list_local_models()
    return {
        "default": DEFAULT_MODEL,
        "ollama": local or [DEFAULT_MODEL],
        "cloud_enabled": bool(CLOUD_API_BASE and CLOUD_MODEL),
        "cloud_model": CLOUD_MODEL,
        "code_exec_enabled": is_sandbox_available(),
    }


@app.get("/api/conversations")
async def get_conversations(q: str = Query(default="")) -> list[dict]:
    return list_conversations(search=q)


@app.post("/api/conversations")
async def new_conversation(req: ConversationSettingsRequest | None = Body(default=None)) -> dict:
    return create_conversation(
        friend_mode=bool(req.friend_mode) if req and req.friend_mode is not None else False,
        roast_level=req.roast_level if req and req.roast_level is not None else "gentle",
    )


@app.patch("/api/conversations/{conv_id}/settings")
async def update_settings(conv_id: str, req: ConversationSettingsRequest) -> dict:
    if get_conversation(conv_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    updated = update_conversation_settings(
        conv_id,
        friend_mode=req.friend_mode,
        roast_level=req.roast_level,
    )
    assert updated is not None
    return updated


@app.patch("/api/conversations/{conv_id}")
async def rename_conversation(conv_id: str, req: RenameRequest) -> dict[str, object]:
    update_conversation_title(conv_id, req.title)
    return {"id": conv_id, "title": req.title.strip()[:80] or "New Chat"}


@app.get("/api/conversations/{conv_id}/messages")
async def conversation_messages(conv_id: str) -> list[dict]:
    return get_messages(conv_id)


@app.post("/api/conversations/{conv_id}/truncate")
async def truncate_conversation(conv_id: str, req: TruncateRequest) -> dict[str, int]:
    deleted = delete_messages_from(conv_id, req.from_message_id)
    return {"deleted": deleted}


@app.get("/api/conversations/{conv_id}/docs")
async def conversation_docs(conv_id: str) -> list[dict]:
    return list_chat_docs(conv_id)


@app.delete("/api/conversations/{conv_id}")
async def remove_conversation(conv_id: str) -> dict[str, bool]:
    delete_conversation(conv_id)
    return {"deleted": True}


MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB cap to protect 8 GB RAM laptops


@app.post("/api/upload")
async def upload_document(
    file: UploadFile = File(...),
    conversation_id: str = Form(default=""),
) -> dict[str, object]:
    if conversation_id and get_conversation(conversation_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    buf = bytearray()
    while True:
        chunk = await file.read(65536)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File too large. Maximum size is 10 MB.")
    raw = bytes(buf)
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")
    filename = file.filename or "uploaded.txt"
    try:
        count = await ingest_document(filename, raw, conversation_id=conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    duplicate = count == -1
    indexed = 0 if duplicate else count
    resp: dict[str, object] = {
        "filename": filename,
        "chunks_indexed": indexed,
        "conversation_id": conversation_id,
    }
    if duplicate:
        resp["duplicate"] = True
        resp["warning"] = "Duplicate file skipped (already indexed in this chat)."
    elif indexed == 0 and filename.lower().endswith(".pdf"):
        resp["warning"] = "No extractable text found in PDF (it may be scanned or image-only)."
    return resp


@app.post("/api/tools/run_python")
async def execute_approved_python(req: RunPythonRequest) -> dict[str, str]:
    if not is_sandbox_available():
        raise HTTPException(
            status_code=403,
            detail="Code execution is disabled because no OS/container sandbox (Docker) is configured.",
        )
    output = await run_python(req.code)
    return {"output": output}


@app.post("/api/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    if get_conversation(req.conversation_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for event in run_agent_stream(
                conv_id=req.conversation_id,
                user_message=req.message,
                model=req.model,
                provider=req.provider,
                use_tools=req.use_tools,
                force_web_search=req.force_web_search,
                auto_approve_code=req.auto_approve_code,
                friend_mode=req.friend_mode,
                roast_level=req.roast_level,
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'content': str(exc)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")

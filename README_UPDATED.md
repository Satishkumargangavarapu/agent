# Local AI Agent & LLM Training Platform — Updated Pin-to-Pin Guide

Complete, file-by-file and function-by-function documentation of everything built in `d:\llm`, specifically tuned for **Windows 64-bit • Intel Core i5-8250U (4C/8T) • 8 GB RAM • Intel UHD Graphics 620 (CPU-only)**.

> **GitHub Repository:** `https://github.com/Satishkumargangavarapu/agent.git`  
> **Original Blueprint:** [README.md](README.md) (preserved for reference)

---

## 1. What This Project Does

This project combines **two complete systems** in one lightweight repository (no Docker, no PostgreSQL, no heavy VRAM required):

1. **ChatGPT / Gemini-Style Local AI Agent** (`backend/` + `frontend/`):
   * Streaming Markdown chat UI with code blocks, copy buttons, stop button, conversation sidebar, and PDF/TXT upload.
   * **Automatic Live Web Search** (Brave-first via `ddgs` with `auto`/`bing` fallback and 5-minute TTL cache) for current facts, prices, currency rates, news, and uncertain answers.
   * **Code Generation** that streams immediately token-by-token (no buffering stall on ```` ```python ```` blocks).
   * **Sandboxed Python Execution** (`run_python`) with a 5-second timeout.
   * **Local Document RAG** (PDF/TXT chunking + Ollama `nomic-embed-text` embeddings + NumPy cosine similarity in SQLite).
   * **Self-Learning Loop** that records unique web-grounded Q&A pairs to `backend/data/self_train.jsonl` without evicting the chat LLM from RAM.
   * **Detailed Tutor-Style Explanations** (direct summary first, headings/bullets, analogies, commented code + walkthrough).
2. **LLM Training Pipeline** (`training/`):
   * **Local CPU From-Scratch Transformer (`TinyGPT`, 5.87M params)** using RoPE, RMSNorm, SwiGLU, byte-level BPE tokenizer, multi-dataset mixing, and **0%-padding contiguous token packing**.
   * **Cloud GPU Fine-Tuning (`sft_unsloth.ipynb`, `dpo_align.ipynb`)** using Unsloth + QLoRA on Google Colab/Kaggle free T4 GPUs, plus `export_gguf.py` to load your trained `.gguf` into local Ollama.

---

## 2. End-to-End Architecture

```mermaid
flowchart TD
    UI["Frontend (React + Vite :5173)\nApp.jsx • index.css"] -->|"POST /api/chat (SSE stream)"| API["FastAPI Server (:8000)\nbackend/app/main.py"]
    API --> MEM["SQLite Storage\nbackend/app/memory.py (agent.db)"]
    API --> AGENT["ReAct Agent Loop\nbackend/app/agent.py"]

    AGENT -->|"Live / forced / uncertain query"| WEB["Web Search (ddgs)\nbackend/app/tools/web_search.py\nBrave -> Auto -> Bing + TTL cache"]
    AGENT -->|"Tool call: run_python"| PY["Python Sandbox\nbackend/app/tools/code_exec.py"]
    AGENT -->|"Tool call: search_docs"| RAG["Local RAG\nbackend/app/rag.py"]
    AGENT -->|"Direct / Grounded stream"| LLM["LLM Client (httpx pool + retry)\nbackend/app/llm_client.py"]
    AGENT -.->|"Background task (deduplicated)"| LEARN["Self-Learning\nbackend/app/self_learn.py\n(self_train.jsonl)"]

    LLM --> OLLAMA["Local Ollama (:11434)\nqwen2.5:3b / llama3.2 / qwen2.5:1.5b"]
    LLM -.->|"Optional provider='cloud'"| CLOUD["OpenAI-Compatible Cloud API"]
    RAG --> EMB["Ollama nomic-embed-text\n(on PDF/TXT upload & doc search)"]
```

### Step-by-Step Request Flow (`/api/chat`)
1. User types a message in `frontend/src/App.jsx` and sends `POST /api/chat` with `conversation_id`, `message`, `model`, `provider`, `use_tools`, and `force_web_search`.
2. `main.py` calls `run_agent_stream()` in `agent.py` and streams Server-Sent Events (`data: {...}\n\n`).
3. `agent.py` loads recent history from SQLite (`memory.py`), saves the new user message, and sets the conversation title on the first turn.
4. **Routing decision:**
   * If `use_tools` is ON and either `force_web_search` is True or `needs_live_web_search(user_message)` matches (e.g., `current`, `today`, `usd`, `inr`, `price`, `rate`, `news`, `search`, `latest`, etc.) — **while excluding pure coding prompts** — it immediately runs `web_search()`, streams `tool_call` and `tool_result` SSE events, builds a grounded prompt reusing the exact same `SYSTEM_PROMPT` (to preserve Ollama's KV cache!), streams the answer, and saves the deduplicated Q&A to `self_train.jsonl` in the background.
   * Otherwise, it streams directly from `chat_stream()` using the **minimal prefix buffer** (`_could_be_tool_prefix()`), which only waits if output starts with ```` ```tool ```` or `{"tool"` — normal text and code blocks (```` ```python ````, etc.) stream immediately from token 1.
   * If the LLM emits a tool call JSON (`web_search`, `run_python`, or `search_docs`), the agent runs the tool, emits `tool_call` / `tool_result`, feeds the result back, and continues (up to 3 tool steps).
   * If the LLM answers directly with uncertainty (`looks_uncertain()` — e.g., `"I don't know"`, `"knowledge cutoff"`, `"no access to real-time"`), it automatically falls back to `web_search`, streams `"Updated with live web search:"`, and records the learned Q&A to `self_train.jsonl`.

---

## 3. Complete Project Directory Tree

```text
d:\llm\
├── .gitignore                                # Excludes .venv, node_modules, caches, *.db, *.jsonl, *.pt, *.gguf
├── .vscode\
│   └── settings.json                         # Points VS Code/Pylance to d:\llm\.venv & extraPaths
├── README.md                                 # Original hardware-tailored blueprint
├── README_UPDATED.md                         # This complete pin-to-pin documentation
│
├── backend\
│   ├── requirements.txt                      # FastAPI, uvicorn, httpx, pydantic, ddgs, pypdf, numpy, python-multipart
│   ├── app\
│   │   ├── __init__.py                       # Package marker
│   │   ├── config.py                         # All env-var settings & i5-8250U / 8 GB RAM tuning defaults
│   │   ├── main.py                           # FastAPI app, lifespan warmup, CORS, REST & SSE endpoints
│   │   ├── agent.py                          # ReAct loop, auto web routing, prefix streaming, uncertainty fallback
│   │   ├── llm_client.py                     # Pooled async httpx client for Ollama /api/chat & Cloud /chat/completions
│   │   ├── memory.py                         # SQLite CRUD for conversations, messages, and NumPy cosine vector search
│   │   ├── rag.py                            # PDF/TXT extraction, overlapping chunker, embedding & search_docs
│   │   ├── self_learn.py                     # Deduplicated self_train.jsonl logger + optional AUTO_EMBED_LEARNED
│   │   └── tools\
│   │       ├── __init__.py                   # Package marker
│   │       ├── web_search.py                 # Brave-first ddgs search, query cleaner, URL stripper, 5-min TTL cache
│   │       └── code_exec.py                  # Isolated subprocess Python runner with 5s timeout & 3000-char cap
│   ├── data\
│   │   ├── agent.db                          # Runtime SQLite database (auto-created, gitignored)
│   │   └── self_train.jsonl                  # Runtime self-learned ChatML dataset (auto-created, gitignored)
│   └── tests\
│       └── test_backend.py                   # 10 pytest tests covering API, DB, RAG, tools, search, streaming, learning
│
├── frontend\
│   ├── index.html                            # HTML root loading /src/main.jsx
│   ├── package.json                          # React 18, react-markdown, lucide-react, Vite 5
│   ├── package-lock.json                     # Locked npm dependency versions
│   ├── vite.config.js                        # Vite dev server (:5173) with /api proxy to 127.0.0.1:8000
│   └── src\
│       ├── main.jsx                          # React entry point mounting <App />
│       ├── App.jsx                           # Full ChatGPT-style UI, SSE reader, CodeBlock copy, Stop, toggles
│       └── index.css                         # Dark theme + Markdown heading/list/code/blockquote styling
│
└── training\
    ├── 01_tiny_llm_scratch\
    │   ├── requirements.txt                  # torch, tokenizers<1.0.0, datasets, tqdm
    │   ├── tokenizer.py                      # Byte-level BPE tokenizer trainer/loader with special tokens
    │   ├── model.py                          # TinyGPT decoder-only Transformer (RoPE, RMSNorm, SwiGLU, SDPA)
    │   ├── train.py                          # Multi-dataset mixing + 0%-padding token packing + val split + warmup
    │   ├── generate.py                       # CLI text generator (temperature + top-k sampling)
    │   ├── checkpoints\
    │   │   ├── tokenizer.json                # Trained BPE vocabulary (gitignored)
    │   │   └── tiny_gpt.pt                   # Best validation-loss TinyGPT checkpoint (gitignored)
    │   └── tests\
    │       └── test_training.py              # 3 pytest tests for RMSNorm, RoPE, TinyGPT, tokenizer, packing, generation
    │
    └── 02_cloud_finetune\
        ├── sft_unsloth.ipynb                 # Colab/Kaggle T4 QLoRA SFT (FineTome + Glaive Tools + Magicoder, packing=True)
        ├── dpo_align.ipynb                   # DPO alignment notebook (auto CPU/GPU fallback, D: cache, processing_class)
        ├── export_gguf.py                    # Generates Ollama Modelfile and optionally runs `ollama create`
        └── unsloth_compiled_cache\
            └── moe_utils.py                  # Auto-generated Unsloth cache artifact
```

---

## 4. Pin-to-Pin Code Breakdown (Every File Explained)

### A. Backend (`backend/app/`)

#### 1. [backend/app/config.py](backend/app/config.py)
Centralizes all paths and runtime tuning parameters loaded from environment variables:
* `OLLAMA_BASE_URL` = `"http://127.0.0.1:11434"`
* `DEFAULT_MODEL` = `"qwen2.5:3b"` (nearly 2x faster than `llama3.2:latest` on i5-8250U)
* `EMBED_MODEL` = `"nomic-embed-text"`
* `OLLAMA_NUM_CTX` = `2560` (fits multi-turn history + full answers without truncation)
* `OLLAMA_NUM_THREAD` = `4` (matches the 4 physical cores of i5-8250U)
* `OLLAMA_MAX_TOKENS` = `1536` (prevents long roadmaps/code walkthroughs from cutting off)
* `OLLAMA_KEEP_ALIVE` = `"30m"` (keeps model warm in RAM between chats)
* `MAX_HISTORY_MESSAGES` = `8`, `MAX_HISTORY_CHARS` = `4000`
* `AUTO_EMBED_LEARNED` = `"0"` (disabled by default so `nomic-embed-text` does not evict `qwen2.5:3b` from 8 GB RAM)
* Optional Cloud OpenAI-compatible vars: `CLOUD_API_BASE`, `CLOUD_API_KEY`, `CLOUD_MODEL`
* Creates `backend/data/` automatically and points `DB_PATH` to `backend/data/agent.db`.

#### 2. [backend/app/main.py](backend/app/main.py)
FastAPI application entry point:
* Calls `init_db()` eagerly on import and inside `lifespan` so the SQLite tables always exist.
* `_warmup_ollama()`: Background task started on server startup using the **exact same options** (`num_ctx`, `num_thread`, `keep_alive`) as `chat_stream()`, so Ollama does not reload the model on the first user message. Cancels cleanly on shutdown.
* Adds permissive `CORSMiddleware` so Vite (`:5173`) can talk to FastAPI (`:8000`).
* Pydantic model `ChatRequest`: `conversation_id`, `message`, `model`, `provider`, `use_tools`, `force_web_search`.
* Exposes REST endpoints and the SSE `/api/chat` stream (see Section 5).

#### 3. [backend/app/agent.py](backend/app/agent.py)
Core orchestration brain:
* `SYSTEM_PROMPT`: Structured tutor prompt (1. direct summary, 2. step-by-step `###` headings & bullets, 3. simple analogy/example, 4. complete commented code + walkthrough + sample output). Reused identically across direct and web-grounded turns so Ollama keeps its KV cache warm.
* `LIVE_INTENT_PATTERN` & `CODE_INTENT_PATTERN`:
  * `needs_live_web_search(text)` detects live/current/search/currency/news/weather/who-is queries while skipping pure coding requests (`write`, `generate`, `create`, `code`, `function`, etc.) unless live keywords are also present.
* `_could_be_tool_prefix(stripped)`: Buffers tokens **only** while the output prefix could match ```` ```tool ```` or `{"tool"`. Markdown code blocks like ```` ```python ```` or ```` ```js ```` stream immediately without waiting.
* `UNCERTAINTY_PATTERN` & `looks_uncertain(text)`: Detects when the LLM admits it doesn't know (`"I don't know"`, `"knowledge cutoff"`, `"no access to real-time"`, etc.) and triggers an automatic web-search retry.
* `_trim_history(history, max_msgs)`: Cleans conversation history by collapsing consecutive `user` turns (e.g., from an aborted stream), dropping trailing unanswered `user` rows, and enforcing `MAX_HISTORY_CHARS`.
* `_extract_tool_call(text)`: Extracts JSON from fenced ` ```tool ` / ` ```json ` blocks or raw JSON, cleans trailing commas (`r",\s*}"`), and validates the tool name against `{"web_search", "run_python", "search_docs"}`.
* `_execute_tool(name, tool_input)`: Dispatches to `web_search`, `run_python`, or `search_docs` with exception catching.
* `_schedule_learn(...)` + `_BG_TASKS`: Fires `record_learned_example()` in the background while holding a strong reference so Python's garbage collector never drops the task mid-execution.
* `_stream_grounded_web_answer(...)`: Runs `web_search`, emits `tool_call`/`tool_result`, asks the LLM to format a 3-part answer (**Direct Answer**, **Source Summary**, **Quick Note**) using only the live snippets (capped to `850` chars), persists the reply, and records valid results to `self_train.jsonl`.
* `run_agent_stream(...)`: Main async generator orchestrating routing, streaming, uncertainty fallback, and up to 3 ReAct tool steps.

#### 4. [backend/app/llm_client.py](backend/app/llm_client.py)
Async LLM & embedding transport layer:
* Shared `httpx.AsyncClient` connection pool (`max_connections=20`, `max_keepalive_connections=10`, `connect=5s`, `read=120s`) to avoid repeated TCP handshakes.
* `list_local_models()`: Calls Ollama `GET /api/tags` and filters out embedding models (`"embed"`).
* `chat_stream(...)`:
  * **Ollama path:** Uses native `POST /api/chat` with `stream: True`, `keep_alive`, and `options` (`temperature`, `num_ctx`, `num_thread`, `num_predict`).
  * **Cloud path:** Uses OpenAI-compatible `POST {CLOUD_API_BASE}/chat/completions` with Bearer token auth when `provider="cloud"`.
  * Retries up to 3 times with linear backoff (`0.4s`, `0.8s`) on `httpx.HTTPError`.
* `embed_text(text)`: Calls Ollama `POST /api/embeddings` using `nomic-embed-text`, backed by a `256`-entry LRU `OrderedDict` cache (`_EMBED_CACHE`) and 3 retry attempts.

#### 5. [backend/app/memory.py](backend/app/memory.py)
SQLite persistence and in-process vector search:
* `init_db()`: Creates `conversations`, `messages` (foreign key `ON DELETE CASCADE`), and `doc_chunks`.
* Conversation CRUD: `create_conversation()`, `list_conversations()`, `update_conversation_title()`, `delete_conversation()`.
* Message CRUD: `add_message()`, `get_messages(limit=50)` (fetches newest `limit` rows, reverses into chronological order).
* Vector storage: `store_doc_chunks()` JSON-serializes float embeddings; `search_doc_chunks(query_emb, top_k=4)` computes exact **NumPy cosine similarity** (`np.dot(q, v) / (||q|| * ||v||)`) and returns the top-k ranked matches.

#### 6. [backend/app/rag.py](backend/app/rag.py)
Local Retrieval-Augmented Generation (no external vector DB server needed):
* `chunk_text(text, chunk_size=700, overlap=100)`: Collapses whitespace and slices overlapping windows so sentences aren't split blindly across chunk boundaries.
* `extract_text_from_bytes(filename, raw)`: Uses `pypdf.PdfReader` for `.pdf` files and UTF-8 decoding (`errors="ignore"`) for `.txt`/`.md` files.
* `ingest_document(filename, raw)`: Extracts -> chunks -> embeds with Ollama `embed_text()` -> stores in SQLite via `store_doc_chunks()`.
* `search_docs(query, top_k=4)`: Embeds the query, retrieves top matching chunks, and formats `[Source: ... | Score: ...]` citations.

#### 7. [backend/app/self_learn.py](backend/app/self_learn.py)
Continuous dataset builder from live web answers:
* `_load_seen_questions(path)`: Reads existing questions in `self_train.jsonl` (case-insensitive) to deduplicate entries.
* `record_learned_example(question, search_results, answer, train_path=None)`: Appends unique ChatML records (`{"messages": [{"role": "user", ...}, {"role": "assistant", ...}], "context": ...}`) to `self_train.jsonl`. Resolves `SELF_TRAIN_PATH` dynamically at call time so `pytest` monkeypatching works cleanly. Only calls `embed_text()` if `AUTO_EMBED_LEARNED=1`.
* `get_self_learn_status(train_path=None)`: Returns `{ "learned_examples": count, "dataset_path": ..., "auto_embed": ... }`.

#### 8. [backend/app/tools/web_search.py](backend/app/tools/web_search.py)
Fast live web search using `ddgs`:
* `clean_search_query(query)`: Strips filler prefixes (`"what is the"`, `"tell me"`, `"can you find/search/check"`, `"please"`) and normalizes typos like `"in to"` -> `"to"`.
* `_format_source_label(href)`: Discards Bing's 250-char `/go/v1/...` encrypted redirect URLs and extracts only a clean short hostname (e.g., `xe.com`).
* `_search_sync(query, max_results=3)`:
  * Checks a 5-minute (`300s`), `128`-entry in-memory TTL cache (`_SEARCH_CACHE`).
  * Queries backends in speed/quality order: **`brave` -> `auto` -> `bing`** (6s timeout per backend).
  * Caps titles (`70` chars) and snippets (`200` chars) so all 3 results fit cleanly in ~550 chars.
* `web_search(query, max_results=3)`: Runs `_search_sync` in a worker thread via `asyncio.to_thread` so FastAPI stays non-blocking.

#### 9. [backend/app/tools/code_exec.py](backend/app/tools/code_exec.py)
Safe local Python snippet runner:
* Writes generated code to a temporary `.py` file, runs `[sys.executable, "-I", script_path]` (isolated mode), enforces a strict **5-second timeout**, captures stdout/stderr, truncates output to `3000` chars, and always deletes the temp file in `finally`.

#### 10. [backend/tests/test_backend.py](backend/tests/test_backend.py)
`10` automated tests using `pytest`, `TestClient`, `tmp_path` isolated DB/JSONL fixtures (zero pollution of `backend/data/`), and `AsyncMock`:
1. `test_health_and_models`
2. `test_conversation_crud_and_messages`
3. `test_rag_chunking_and_vector_search`
4. `test_code_exec_tool` (normal output, stderr exception, 5s timeout)
5. `test_web_search_error_handling` (mocked success + exception fallback)
6. `test_tool_extraction_and_history_trimming` (trailing comma cleanup, invalid tool rejection, code vs live intent, orphan user collapse, `/go/v1/` URL stripping)
7. `test_live_web_search_auto_routing_in_chat`
8. `test_uncertainty_auto_web_search_and_self_learning` (includes deduplication check)
9. `test_code_generation_streams_without_buffering` (proves ```` ```python ```` emits multiple live SSE token events)
10. `test_upload_and_chat_streaming` (empty file 400 check, valid file indexing, SSE token assembly)

---

### B. Frontend (`frontend/`)

* **[frontend/vite.config.js](frontend/vite.config.js):** Runs Vite dev server on port `5173` and proxies `/api/*` to `http://127.0.0.1:8000` (avoids CORS issues in dev).
* **[frontend/index.html](frontend/index.html) & [frontend/src/main.jsx](frontend/src/main.jsx):** Standard HTML shell and React 18 `StrictMode` mount.
* **[frontend/src/App.jsx](frontend/src/App.jsx):**
  * `CodeBlock` component: Detects fenced code blocks vs inline code, adds a **Copy** button using `navigator.clipboard` with `"Copied"` feedback.
  * Topbar controls: Model selector (populated from `/api/models`), **Tools: ON/OFF**, **Web: AUTO/ALWAYS**, and **Upload Doc** (`.txt`, `.md`, `.pdf` -> `POST /api/upload`).
  * Sidebar: **New Chat**, clickable conversation list, delete button, and document upload status text.
  * Empty-state starter chips for 1-click testing (USD to INR rate, Python binary search, latest AI news).
  * SSE stream parser (`ReadableStream` + `TextDecoder` splitting `\n\n` frames) rendering live `tool_call` / `tool_result` boxes and incremental Markdown tokens.
  * **Stop** button wired to `AbortController` to cancel streaming immediately mid-response.
* **[frontend/src/index.css](frontend/src/index.css):** GitHub-dark palette (`#0d1117` / `#161b22` / `#1c2128` / `#3b82f6`), responsive sidebar + message container (`max-width: 860px`), styled Markdown typography (`h1`/`h2`/`h3`, `p`, `ul`/`ol`, `blockquote`, `hr`, links, inline `code`, fenced `pre`), copy button positioning, starter chips, and `92%` max-width assistant bubbles.

---

### C. Local CPU LLM Training (`training/01_tiny_llm_scratch/`)

* **[tokenizer.py](training/01_tiny_llm_scratch/tokenizer.py):** Trains and loads a byte-level BPE tokenizer (`tokenizers<1.0.0`, pinned to `0.23.3` because `tokenizers 1.0.0` removed `trainers`) with special tokens `["<|pad|>", "<|endoftext|>", "<|user|>", "<|assistant|>"]`.
* **[model.py](training/01_tiny_llm_scratch/model.py):** Modern decoder-only Transformer (`TinyGPT`, ~5.87M params at default config `vocab=4096, dim=256, n_layers=6, n_heads=4, max_seq_len=128..256`):
  * `RMSNorm` normalization
  * `precompute_rope_freqs` & `apply_rope` (Rotary Positional Embeddings)
  * `CausalSelfAttention` using PyTorch `F.scaled_dot_product_attention(..., is_causal=True)`
  * `SwiGLU` gated MLP feed-forward block
  * Weight tying between `tok_emb` and `lm_head`
* **[train.py](training/01_tiny_llm_scratch/train.py):**
  * Multi-dataset loader supporting `roneneldan/TinyStories`, `Salesforce/wikitext` (`wikitext-2-raw-v1`), and `tatsu-lab/alpaca` (formatted as `<|user|> ... <|assistant|> ...`), plus local `--input` text files and a built-in fallback corpus.
  * Deduplicates and shuffles examples (`seed=42`).
  * `pack_token_stream()`: Concatenates all documents separated by `<|endoftext|>` (**0% wasted padding tokens**).
  * `90/10` train/validation split, `AdamW` (`weight_decay=0.1`), 10% linear warmup + cosine LR decay, gradient clipping (`1.0`), periodic validation loss checks, and saves the best checkpoint to `checkpoints/tiny_gpt.pt`.
  * **Verified CPU Training Run:** Trained on `22,906` packed tokens from `alpaca` (`299` samples) in `135.9s`, improving `val_loss` from `6.870` -> `6.4553`.
* **[generate.py](training/01_tiny_llm_scratch/generate.py):** Loads `tiny_gpt.pt` with `weights_only=True` and generates tokens autoregressively using temperature + top-k sampling.
* **[tests/test_training.py](training/01_tiny_llm_scratch/tests/test_training.py):** `3` tests verifying `RMSNorm`/RoPE tensor shapes, `TinyGPT` forward/loss finiteness, and full BPE train -> pack -> batch -> save -> generate roundtrip.

---

### D. Cloud GPU Fine-Tuning (`training/02_cloud_finetune/`)

* **[sft_unsloth.ipynb](training/02_cloud_finetune/sft_unsloth.ipynb):** Google Colab / Kaggle T4 notebook fine-tuning `unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit` with QLoRA (`r=16`) on a shuffled mix of:
  1. `mlabonne/FineTome-100k` (general chat/instruction)
  2. `glaiveai/glaive-function-calling-v2` (tool/function calling)
  3. `ise-uiuc/Magicoder-OSS-Instruct-75K` (coding)
  * Uses `SFTConfig(packing=True)` (0 wasted padding tokens), saves `lora_sft_model`, and exports `q4_k_m` GGUF.
* **[dpo_align.ipynb](training/02_cloud_finetune/dpo_align.ipynb):** Direct Preference Optimization notebook using `trl-lib/ultrafeedback_binarized` and `processing_class=tokenizer`. Auto-detects `lora_sft_model` existence and CPU vs. GPU (falls back to `Qwen/Qwen2.5-0.5B-Instruct` on CPU without `4-bit` bitsandbytes) and sets `HF_HOME="D:/llm/.hf_cache"` when running locally on Windows.
* **[export_gguf.py](training/02_cloud_finetune/export_gguf.py):** Generates an Ollama `Modelfile` pointing to your exported `.gguf` and optionally executes `ollama create <name> -f Modelfile`.

---

## 5. API & SSE Events Reference

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Returns `{"status": "ok"}` |
| `GET` | `/api/models` | Lists local non-embed Ollama models, default model, and cloud status |
| `GET` | `/api/self-learn/status` | Returns `learned_examples`, `dataset_path`, and `auto_embed` |
| `GET` | `/api/conversations` | Lists all conversations ordered newest first |
| `POST` | `/api/conversations` | Creates a new conversation (`id`, `title`, `created_at`) |
| `GET` | `/api/conversations/{id}/messages` | Returns message history for a conversation |
| `DELETE` | `/api/conversations/{id}` | Deletes a conversation and its messages |
| `POST` | `/api/upload` | Multipart upload (`.txt`, `.md`, `.pdf`) -> chunks, embeds, indexes into SQLite |
| `POST` | `/api/chat` | Streams SSE events from `run_agent_stream` |

### SSE Event Types (`POST /api/chat`)
* `{"type": "tool_call", "tool": "web_search", "input": "..."}` — Tool started
* `{"type": "tool_result", "tool": "web_search", "output": "..."}` — Preview of tool output (up to 500 chars)
* `{"type": "token", "content": "..."}` — Live streamed response chunk
* `{"type": "error", "content": "..."}` — Error details if something failed
* `{"type": "done"}` — Stream finished

---

## 6. Storage Formats

### SQLite (`backend/data/agent.db`)
* `conversations(id TEXT PRIMARY KEY, title TEXT, created_at TIMESTAMP)`
* `messages(id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT, role TEXT, content TEXT, created_at TIMESTAMP)`
* `doc_chunks(id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT, content TEXT, embedding TEXT)` (JSON-encoded float list)

### Self-Learning Dataset (`backend/data/self_train.jsonl`)
One deduplicated JSON object per line, ready for SFT:
```json
{
  "messages": [
    {"role": "user", "content": "what is current dollar value in inr?"},
    {"role": "assistant", "content": "..."}
  ],
  "context": "[1] 1 USD to INR ... (clean snippets, no /go/v1/ tracking URLs)"
}
```

---

## 7. Real Measured Benchmarks (On Your Laptop)

| Metric | Before Optimization | After Optimization |
| :--- | :--- | :--- |
| **Web search latency** | `8.23s` (`bing`) / `No results` (`duckduckgo`) | **`1.14s`** (`brave`-first, **`0.27ms`** cached) |
| **Search prompt cleanliness** | ~1,400 chars with 250-char `/go/v1/` garbage | **`557` clean chars** (`has_go_v1=False`) |
| **LLM TTFT (`qwen2.5:3b`)** | `7.28s` (cold / evicted by `nomic-embed-text`) | **`0.56s`** (warm, KV cache reused) |
| **Model generation speed** | `llama3.2:latest`: `5.7 tok/s` | **`qwen2.5:3b`: `10.3 tok/s`** |
| **Code-block streaming** | Buffered until complete | **Streams from token 1** |
| **Automated test suite** | None | **`13 passed in 11.52s`** + Vite build **`6.34s`** |

---

## 8. Installed Libraries & Versions

### Python (`d:\llm\.venv`, Python `3.13.17`)
* **Backend:** `fastapi`, `uvicorn[standard]`, `httpx`, `pydantic`, `ddgs` (`9.16.1`), `pypdf`, `numpy`, `python-multipart`
* **Training:** `torch` (`2.16.0+cpu`), `tokenizers` (`0.23.3`, pinned `<1.0.0`), `datasets`, `tqdm`
* **Testing:** `pytest` (`9.2.0`)

### Frontend (`d:\llm\frontend\node_modules`, Node `v24.18.0`)
* `react` (`18.3.1`), `react-dom` (`18.3.1`), `react-markdown` (`9.0.1`), `lucide-react` (`0.460.0`), `vite` (`5.4.21`), `@vitejs/plugin-react`

---

## 9. Commands to Run Everything

### Start Backend (Terminal 1)
```powershell
cd d:\llm\backend
d:\llm\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

### Start Frontend (Terminal 2)
```powershell
cd d:\llm\frontend
npm run dev
```
Open: `http://localhost:5173`

### Optional: Pull Faster 1.5B Model for CPU
```powershell
ollama pull qwen2.5:1.5b
```
*(Select `qwen2.5:1.5b` in the top dropdown in the UI for faster streaming.)*

### Run All Tests & Production Build
```powershell
d:\llm\.venv\Scripts\python.exe -m pytest d:\llm\backend\tests d:\llm\training\01_tiny_llm_scratch\tests -v
cd d:\llm\frontend; npm run build
```

### Train & Test Local TinyGPT (uses `D:` drive for Hugging Face cache)
```powershell
$env:HF_HOME = "d:\llm\.hf_cache"
cd d:\llm\training\01_tiny_llm_scratch
d:\llm\.venv\Scripts\python.exe train.py --datasets tinystories,wikitext,alpaca --samples-per-dataset 500 --steps 300
d:\llm\.venv\Scripts\python.exe generate.py --prompt "Once upon a time" --max-tokens 60
```

### Import a Cloud-Trained GGUF into Ollama
```powershell
cd d:\llm\training\02_cloud_finetune
d:\llm\.venv\Scripts\python.exe export_gguf.py --gguf path\to\model-q4_k_m.gguf --name my-assistant --register
```

### VS Code Notebook Tip
If VS Code shows `Cannot find module datasets` in `.ipynb` files, click **Select Kernel** (top-right) -> **Python Environments** -> choose **`d:\llm\.venv\Scripts\python.exe`** (already configured in [.vscode/settings.json](.vscode/settings.json)).

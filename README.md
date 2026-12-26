# Local AI Agent & LLM Training Platform

A lightweight ChatGPT / Gemini-style local AI assistant and LLM training repository, tuned for **Windows 64-bit • CPU-only laptops (e.g., Intel Core i5-8250U, 8 GB RAM, no CUDA GPU)** and hardened on branch `fix/qa-hardening`.

> **Repository:** `https://github.com/Satishkumargangavarapu/agent.git`  
> **Original Hardware Blueprint:** [BLUEPRINT.md](BLUEPRINT.md)  
> **QA & Hardening Reports:** [TEST_REPORT.md](TEST_REPORT.md) • [FIX_REPORT.md](FIX_REPORT.md)

---

## 1. Key Features

### Chat & Frontend (`frontend/`)
* **Streaming Markdown UI:** Real-time Server-Sent Events (SSE) token streaming with syntax-highlighted code blocks (`highlight.js` + **Copy** button), **LaTeX math** (`KaTeX`), GFM tables, and a **Stop** button.
* **Edit & Regenerate:** Edit any sent user message (replays from that turn) or regenerate the latest assistant response via `POST /api/conversations/{id}/truncate`.
* **Better Sidebar:** Inline **Rename** (`PATCH`), live **Search** across chat titles and message text (`?q=`), **Date Groups** (`Today`, `Yesterday`, `Previous 7 Days`, `Older`), and attached per-chat document chips.
* **Stream Safety:** Switching, creating, or deleting conversations mid-stream aborts the in-flight request (`activeIdRef` guard) so tokens never leak across chats.
* **Local / Cloud Toggle:** Switch between local Ollama and an optional OpenAI-compatible Cloud API when `CLOUD_API_BASE`, `CLOUD_API_KEY`, and `CLOUD_MODEL` are configured.

### Smarter & Safer Backend (`backend/`)
* **Script-Aware Rolling Memory:** Uses UTF-8/Indic-aware token estimation (`~0.28` tok/ASCII char, `~1.70` tok/non-ASCII char like Telugu) with **`MAX_MESSAGE_TOKENS=850`** (**up to `3,000` English chars, or about `500` Telugu/Indic chars**, shown live in the UI with a clear error message if exceeded), `MAX_INPUT_TOKEN_BUDGET=1250`, `MAX_SUMMARY_TOKENS=180`, `MAX_TOOL_RESULT_TOKENS=900` (shared fairly across all retrieved chunks so chunks 3 and 4 are preserved), `OLLAMA_MAX_TOKENS=1280`, and `OLLAMA_NUM_CTX=3072`. Older turns fold into `conversations.summary` in SQLite. Ollama `prompt_eval_count` and `eval_count` are logged in `app.llm_client`.
* **Deterministic Live FX Rates (`fx_rates.py`):** Currency conversion/rate questions query `open.er-api.com` (fallback `api.frankfurter.dev`) directly in Python—displaying the exact rate, `last updated` timestamp, and clickable source URL, or `"currently unavailable"` on API failure—without letting the LLM invent numbers.
* **Smart Web Search (`web_search.py`):** Brave-first via `ddgs` (`auto`/`bing` fallback, 5-minute TTL cache, real clickable `http(s)` citations saved in `messages.sources`). Code-writing prompts (`"write code to fetch the latest news"`) skip search unless explicitly requested; technical terms (`"learning rate"`, `"electric current"`, `"current directory"`) do not falsely trigger search. Tool loops cap at `3` steps.
* **Per-Chat Document RAG (`rag.py`, `memory.py`):** Scoped per `conversation_id`, supporting **PDF, DOCX, CSV, TXT, and MD** with **drag-and-drop upload**, **10 MB streaming cap (`413`)**, binary/corrupt-PDF rejection (`400`), scanned-PDF warning, and **SHA-256 per-chat deduplication**.
* **Security Hardening:**
  * Python code execution (`run_python`) is **disabled by default** (`ENABLE_CODE_EXEC=0`, `/api/tools/run_python` returns `403`). It runs only when `ENABLE_CODE_EXEC=1` AND Docker is installed (`--network=none --read-only --memory=128m --cpus=0.5 --pids-limit=32 --user=65534:65534`, zero host mounts) plus explicit user approval.
  * External web/document text is wrapped in `<untrusted_data source="...">...</untrusted_data>` (closing tag escaped); follow-up tool calls after reading untrusted data require explicit user approval.
* **Self-Learning Log (`self_learn.py`):** Records deduplicated web-grounded Q&A pairs to `backend/data/self_train.jsonl` without loading extra embedding models during chat (`AUTO_EMBED_LEARNED=0`).

### LLM Training Pipeline (`training/`)
* **Local CPU `TinyGPT` (`training/01_tiny_llm_scratch/`):** `5.87M`-parameter decoder-only Transformer (RoPE, RMSNorm, SwiGLU, SDPA), byte-level BPE tokenizer (`tokenizers<1.0.0`), multi-dataset mixing (`tinystories`, `Salesforce/wikitext`, `tatsu-lab/alpaca`), 0%-padding contiguous packing with whitespace skipping, 90/10 train/val split, and cosine warmup.
* **Cloud GPU Fine-Tuning (`training/02_cloud_finetune/`):** Unsloth + QLoRA SFT (`sft_unsloth.ipynb`) and DPO (`dpo_align.ipynb`) notebooks for Google Colab / Kaggle T4 GPUs, plus `export_gguf.py` for local Ollama registration.

---

## 2. First-Time Setup Steps

Run all commands from the repository root (`./`).

### Prerequisites
* **Python 3.11+** (`py --version`)
* **Node.js 20+** (`node --version`, `npm --version`)
* **Ollama** (`https://ollama.com`)
* **Google Chrome** *(for running Playwright E2E tests without downloading extra Chromium binaries)*

### Step 1: Clone & Create Python Virtual Environment
```powershell
git clone https://github.com/Satishkumargangavarapu/agent.git
cd agent
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### Step 2: Install Python Dependencies (CPU PyTorch + Backend + Training + Pytest)
```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt -r training/01_tiny_llm_scratch/requirements.txt pytest
```

### Step 3: Install Frontend Dependencies
```powershell
cd frontend
npm install
cd ..
```

### Step 4: Pull Local Ollama Models
```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```
*(Optional faster CPU model: `ollama pull qwen2.5:1.5b`)*

---

## 3. Running the App

### Terminal 1 — FastAPI Backend (`:8000`)
```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

### Terminal 2 — React + Vite Frontend (`:5173`)
```powershell
cd frontend
npm run dev
```
Open `http://localhost:5173` in your browser.

---

## 4. Running Tests & Training

### Automated Test Suite (`47` Total Tests: `45` `pytest` + `2` Playwright E2E)
```powershell
# 45 Python tests (12 backend core + 16 edge-case/security + 12 QA fix regressions + 5 TinyGPT training)
.\.venv\Scripts\python.exe -m pytest backend/tests training/01_tiny_llm_scratch/tests -v

# Production build + 2 Playwright browser E2E tests (uses installed Chrome)
cd frontend
npm run build
npm run test:e2e
cd ..
```

### Local TinyGPT Training (CPU)
```powershell
# Run from the repo root so $PWD\.hf_cache resolves to <repo>\.hf_cache (not C:\)
$env:HF_HOME = "$PWD\.hf_cache"
Write-Host "HF_HOME=$env:HF_HOME"
cd training\01_tiny_llm_scratch
..\..\.venv\Scripts\python.exe train.py --datasets tinystories,wikitext,alpaca --samples-per-dataset 500 --steps 300
..\..\.venv\Scripts\python.exe generate.py --prompt "Once upon a time" --max-tokens 60
cd ..\..
```

### Cloud GPU Fine-Tuning (`T3` — Exact Google Colab Steps)
1. Open `https://colab.research.google.com` and upload `training/02_cloud_finetune/sft_unsloth.ipynb`.
2. Go to **Runtime -> Change runtime type -> T4 GPU** and click **Save**.
3. Run all cells to fine-tune `Qwen2.5-1.5B-Instruct` on FineTome + Glaive Tools + Magicoder (`packing=True`) and export `gguf_export/*-q4_k_m.gguf`.
4. *(Optional)* Upload and run `training/02_cloud_finetune/dpo_align.ipynb` in the same session to align `lora_sft_model/` and export `gguf_dpo_export/*-q4_k_m.gguf`.
5. Download the `.gguf` file into a local folder (e.g. `models/my-assistant.gguf`) and import into Ollama:
   ```powershell
   cd training\02_cloud_finetune
   ..\..\.venv\Scripts\python.exe export_gguf.py --gguf ..\..\models\my-assistant.gguf --name my-assistant --register
   cd ..\..
   ```

### VS Code Notebook Tip
If VS Code shows `Cannot find module datasets` in `.ipynb` cells, click **Select Kernel** -> **Python Environments** -> choose `.venv\Scripts\python.exe` (preconfigured in [.vscode/settings.json](.vscode/settings.json)).

---

## 5. Complete Repository File List (`40` Tracked Files)

```text
./
├── .gitignore                                           # Excludes .venv, node_modules, dist, test-results, .hf_cache, *.db, *.jsonl, *.pt, *.gguf
├── .vscode/
│   └── settings.json                                    # Points VS Code/Pylance to .venv\Scripts\python.exe
├── BLUEPRINT.md                                         # Original hardware-tailored architecture blueprint
├── FIX_REPORT.md                                        # Hardening fixes, gap-test results, and diff notes
├── README.md                                            # This project guide
├── TEST_REPORT.md                                       # Initial QA audit report
│
├── backend/
│   ├── requirements.txt                                 # FastAPI, uvicorn, httpx, pydantic, ddgs, pypdf, python-docx, numpy, python-multipart
│   ├── app/
│   │   ├── __init__.py                                  # Package marker
│   │   ├── agent.py                                     # ReAct loop, script-aware rolling memory, classifier, <untrusted_data>, 3-step cap
│   │   ├── config.py                                    # Env vars, token budgets (MAX_MESSAGE_TOKENS=850, MAX_MESSAGE_CHARS=3000), sandbox toggle
│   │   ├── llm_client.py                                # Per-event-loop httpx pool, close_client(), Ollama token logging, LRU embed cache
│   │   ├── main.py                                      # FastAPI server, lifespan warmup/shutdown, validation, 10MB upload cap, REST & SSE endpoints
│   │   ├── memory.py                                    # SQLite (PRAGMA foreign_keys=ON), summaries, sources, per-chat chunks, SHA-256 hash
│   │   ├── rag.py                                       # PDF/DOCX/CSV/TXT/MD extraction, binary/corrupt PDF checks, SHA-256 dedup, cosine search
│   │   ├── self_learn.py                                # Deduplicated backend/data/self_train.jsonl writer
│   │   └── tools/
│   │       ├── __init__.py                              # Package marker
│   │       ├── code_exec.py                             # Disabled by default; Docker-only isolated runner when ENABLE_CODE_EXEC=1
│   │       ├── fx_rates.py                              # Deterministic live FX lookup (open.er-api.com / frankfurter.dev) with last updated & source
│   │       └── web_search.py                            # Brave-first ddgs, chained filler cleanup, real clickable URLs, 5-min TTL cache
│   └── tests/
│       ├── test_backend.py                              # 12 core backend tests
│       ├── test_edge_cases.py                           # 16 security, Unicode, SQLi, cache, boundary, and mode tests
│       └── test_qa_fixes.py                             # 12 regression tests for QA hardening fixes
│
├── frontend/
│   ├── index.html                                       # HTML entry mounting src/main.jsx
│   ├── package.json                                     # React 18, react-markdown, remark-gfm/math, rehype-katex/highlight, Playwright, Vite 5
│   ├── package-lock.json                                # Locked npm dependencies
│   ├── playwright.config.js                             # Playwright config using installed Chrome (channel: 'chrome')
│   ├── vite.config.js                                   # Vite dev server (:5173) proxying /api -> 127.0.0.1:8000
│   ├── src/
│   │   ├── App.jsx                                      # Chat UI, activeIdRef stream guard, edit/retry, rename/search/date groups, dropzone, citations
│   │   ├── index.css                                    # Dark theme, Markdown/table/code/KaTeX styling, drag-and-drop overlay
│   │   └── main.jsx                                     # React root mount
│   └── tests/
│       └── chat.spec.js                                 # 2 Playwright E2E tests (C3 Copy + syntax highlighting, C4 mid-stream chat switch)
│
└── training/
    ├── 01_tiny_llm_scratch/
    │   ├── generate.py                                  # CLI text generator from TinyGPT checkpoint
    │   ├── model.py                                     # TinyGPT (5.87M params: RoPE, RMSNorm, SwiGLU, SDPA)
    │   ├── requirements.txt                             # torch, tokenizers<1.0.0, datasets, tqdm
    │   ├── tokenizer.py                                 # Byte-level BPE tokenizer trainer/loader
    │   ├── train.py                                     # Multi-dataset mixing, 0%-padding token packing, whitespace skip, val split
    │   └── tests/
    │       └── test_training.py                         # 5 TinyGPT, RoPE, causal-mask, tokenizer, and packing tests
    └── 02_cloud_finetune/
        ├── dpo_align.ipynb                              # Colab/Kaggle T4 DPO alignment notebook
        ├── export_gguf.py                               # Ollama Modelfile generator & importer
        └── sft_unsloth.ipynb                            # Colab/Kaggle T4 QLoRA SFT notebook
```

---

## 6. API Endpoints & Environment Variables

### REST & SSE Endpoints
| Method | Endpoint | Notes |
| :--- | :--- | :--- |
| `GET` | `/api/health` | `{"status": "ok"}` |
| `GET` | `/api/models` | Local Ollama models, `default`, `cloud_enabled`, `cloud_model`, `code_exec_enabled` |
| `GET` | `/api/self-learn/status` | `learned_examples`, `dataset_path`, `auto_embed` |
| `GET` | `/api/conversations?q=` | Search titles and message contents, newest first |
| `POST` | `/api/conversations` | Create new conversation |
| `PATCH` | `/api/conversations/{id}` | Rename conversation (max 80 chars; blank -> `"New Chat"`) |
| `GET` | `/api/conversations/{id}/messages` | Messages with `id` and `sources` |
| `POST` | `/api/conversations/{id}/truncate` | Delete from `from_message_id` onward (Edit & Regenerate) |
| `GET` | `/api/conversations/{id}/docs` | Documents attached to this chat |
| `DELETE` | `/api/conversations/{id}` | Delete conversation, messages, and its `doc_chunks` |
| `POST` | `/api/upload` | Multipart (`file`, `conversation_id`). `404` unknown chat, `413` >10 MB, `400` empty/binary/corrupt/bad ext; flags `duplicate` / scanned-PDF `warning` |
| `POST` | `/api/tools/run_python` | Returns `403` unless `ENABLE_CODE_EXEC=1` and Docker is installed |
| `POST` | `/api/chat` | Validates `1..3000` chars & `<=850` est. tokens (`422`), `404` unknown chat, deterministic FX lookup, SSE stream |

### Environment Variables
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama server URL |
| `DEFAULT_MODEL` | `qwen2.5:3b` | Default local model |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model for uploaded documents |
| `OLLAMA_NUM_CTX` | `3072` | Total context window tokens |
| `OLLAMA_NUM_THREAD` | `4` | Physical CPU cores |
| `OLLAMA_MAX_TOKENS` | `1280` | Max completion tokens |
| `OLLAMA_KEEP_ALIVE` | `30m` | Keep model loaded in RAM |
| `MAX_INPUT_TOKEN_BUDGET` | `1250` | History + prompt token budget (leaving headroom for docs + 1280-token reply) |
| `MAX_SUMMARY_TOKENS` | `180` | Max rolling summary tokens (prevents Telugu summaries from overflowing `num_ctx`) |
| `MAX_TOOL_RESULT_TOKENS` | `900` | Max dynamic token budget shared fairly across all returned RAG/web chunks |
| `MAX_MESSAGE_TOKENS` | `850` | Max estimated tokens per user message (~3,000 English chars, **~500 Telugu/Indic chars**) |
| `MAX_MESSAGE_CHARS` | `3000` | Hard character cap per user message |
| `AUTO_EMBED_LEARNED` | `0` | Set `1` only with 16 GB+ RAM |
| `ENABLE_CODE_EXEC` | `0` | Set `1` only when Docker is installed for container isolation |
| `CODE_EXEC_IMAGE` | `python:3.12-alpine` | Docker sandbox image |
| `CLOUD_API_BASE` / `CLOUD_API_KEY` / `CLOUD_MODEL` | `""` | Enables UI **Cloud** toggle when set |

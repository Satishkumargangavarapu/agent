# Local AI Agent & LLM Training Platform — Updated Pin-to-Pin Guide

Complete documentation of everything in `d:\llm`, tuned for **Windows 64-bit • Intel Core i5-8250U (4C/8T) • 8 GB RAM • Intel UHD Graphics 620 (CPU-only)** and hardened on branch `fix/qa-hardening`.

> **GitHub Repository:** `https://github.com/Satishkumargangavarapu/agent.git`  
> **QA & Fix Reports:** [TEST_REPORT.md](TEST_REPORT.md) • [FIX_REPORT.md](FIX_REPORT.md)  
> **Original Blueprint:** [README.md](README.md)

---

## 1. What This Project Does

1. **ChatGPT / Gemini-Style Local AI Agent** (`backend/` + `frontend/`):
   * Streaming Markdown chat UI with **syntax-highlighted code blocks** (`highlight.js` + Copy button), **LaTeX math** (`KaTeX`), GFM tables, **Stop** button, **Edit / Regenerate**, and **Cloud / Local toggle**.
   * **Better Sidebar:** Rename (`PATCH`), search titles + message contents (`?q=`), date groups (`Today`, `Yesterday`, `Previous 7 Days`, `Older`), and per-chat document chips.
   * **Longer Rolling Memory:** Token-budgeted window (`MAX_INPUT_TOKEN_BUDGET=1600`, `OLLAMA_NUM_CTX=3072`, `OLLAMA_MAX_TOKENS=1280`) folding older turns into `conversations.summary` in SQLite.
   * **Smart Live Web Search:** Brave-first via `ddgs` (`auto`/`bing` fallback, 5-min TTL cache, real clickable `http(s)` citations saved in `messages.sources`). Code-writing prompts skip auto web search unless the user explicitly asks to search; technical terms (`learning rate`, `electric current`, `current directory`) are excluded from false triggers.
   * **Per-Chat Document RAG:** Isolated per `conversation_id`, supporting **PDF, DOCX, CSV, TXT, and MD** with **drag-and-drop upload**, **10 MB streaming cap**, binary/corrupt-PDF rejection (`400`/`413`), scanned-PDF warning, and **SHA-256 per-chat deduplication**.
   * **Security Hardening:**
     * Python code execution (`run_python`) is **disabled by default** (`ENABLE_CODE_EXEC=0`) and only enabled when Docker is installed (`--network=none --read-only --memory=128m --cpus=0.5 --pids-limit=32 --user=65534:65534`, zero host mounts) plus user approval.
     * External web/document text is wrapped in `<untrusted_data source="...">...</untrusted_data>` (closing tag escaped) and **any follow-up tool call after reading untrusted data requires explicit user approval**.
   * **Self-Learning Log:** Deduplicated web-grounded Q&A saved to `backend/data/self_train.jsonl` (background embedding off by default via `AUTO_EMBED_LEARNED=0` so `nomic-embed-text` doesn't evict `qwen2.5:3b` on 8 GB RAM).
2. **LLM Training Pipeline** (`training/`):
   * **Local CPU `TinyGPT` (`5.87M` params):** RoPE, RMSNorm, SwiGLU, byte-level BPE tokenizer (`tokenizers<1.0.0`), multi-dataset mixing (`tinystories`, `Salesforce/wikitext`, `tatsu-lab/alpaca`), 0%-padding contiguous packing, whitespace skipping, train/val split, cosine LR warmup.
   * **Cloud GPU Fine-Tuning (`02_cloud_finetune/`):** Unsloth + QLoRA SFT & DPO notebooks for Google Colab / Kaggle T4 GPUs + `export_gguf.py` for Ollama import.

---

## 2. Directory Structure

```text
d:\llm\
├── .gitignore                        # Excludes .venv, node_modules, dist, .hf_cache, *.db, *.jsonl, *.pt, *.gguf
├── .vscode\settings.json             # Points VS Code/Pylance to d:\llm\.venv
├── README.md                         # Original hardware-tailored blueprint
├── README_UPDATED.md                 # This guide (matches current code)
├── TEST_REPORT.md                    # QA audit report
├── FIX_REPORT.md                     # Hardening fixes & gap-test report
│
├── backend\
│   ├── requirements.txt              # fastapi, uvicorn, httpx, pydantic, ddgs, pypdf, python-docx, numpy, python-multipart
│   ├── app\
│   │   ├── config.py                 # Env-var config & 8 GB RAM / sandbox defaults
│   │   ├── main.py                   # FastAPI server, lifespan warmup/shutdown, validation, 10MB streaming upload, SSE /api/chat
│   │   ├── agent.py                  # Token-budgeted rolling memory, smart classifier, untrusted_data guard, 3-step cap
│   │   ├── llm_client.py             # Per-event-loop httpx.AsyncClient (WeakKeyDictionary) + close_client() + embed cache
│   │   ├── memory.py                 # SQLite with PRAGMA foreign_keys=ON, summary, sources, conversation_id, content_hash
│   │   ├── rag.py                    # PDF/DOCX/CSV/TXT/MD extraction, binary/corrupt checks, SHA-256 dedup, cosine search
│   │   ├── self_learn.py             # Deduplicated self_train.jsonl writer
│   │   └── tools\
│   │       ├── web_search.py         # Brave-first ddgs, chained filler cleanup, real clickable URLs, 5-min TTL cache
│   │       └── code_exec.py          # Disabled by default; Docker-only isolated runner when ENABLE_CODE_EXEC=1
│   ├── data\                         # agent.db & self_train.jsonl (auto-created, gitignored)
│   └── tests\
│       ├── test_backend.py           # 12 core API, RAG, citation, streaming, and sandbox tests
│       ├── test_edge_cases.py        # 16 security, Unicode, SQLi, cache, boundary, and mode tests
│       └── test_qa_fixes.py          # 9 regression tests (W8, D5, D2, D3, A3, A4, W9, W3, event-loop lifecycle)
│
├── frontend\
│   ├── package.json                  # react 18, react-markdown, remark-gfm, remark-math, rehype-katex, rehype-highlight, katex, highlight.js, lucide-react, vite 5
│   ├── vite.config.js                # Port 5173, /api proxy -> 127.0.0.1:8000
│   └── src\
│       ├── App.jsx                   # Chat UI, activeIdRef stream isolation, edit/retry, rename/search/date groups, dropzone, sources, approval box
│       └── index.css                 # Dark theme, Markdown/table/code/math typography, drop overlay
│
└── training\
    ├── 01_tiny_llm_scratch\          # tokenizer.py, model.py, train.py, generate.py, requirements.txt, tests\test_training.py (5 tests)
    └── 02_cloud_finetune\            # sft_unsloth.ipynb, dpo_align.ipynb, export_gguf.py
```

---

## 3. API & SSE Reference

| Method | Endpoint | Notes |
| :--- | :--- | :--- |
| `GET` | `/api/health` | `{"status": "ok"}` |
| `GET` | `/api/models` | Local Ollama models, `default`, `cloud_enabled`, `cloud_model`, `code_exec_enabled` |
| `GET` | `/api/self-learn/status` | `learned_examples`, `dataset_path`, `auto_embed` |
| `GET` | `/api/conversations?q=` | Search titles and message contents, ordered newest first |
| `POST` | `/api/conversations` | Create new conversation |
| `PATCH` | `/api/conversations/{id}` | Rename conversation (capped 80 chars; blank -> `"New Chat"`) |
| `GET` | `/api/conversations/{id}/messages` | Returns messages with `id` and parsed `sources` |
| `POST` | `/api/conversations/{id}/truncate` | Deletes from `from_message_id` onward (used by Edit & Regenerate) |
| `GET` | `/api/conversations/{id}/docs` | Lists documents attached to this chat only |
| `DELETE` | `/api/conversations/{id}` | Deletes conversation, messages, and its `doc_chunks` |
| `POST` | `/api/upload` | Multipart (`file`, `conversation_id`). Returns `404` for unknown chat, `413` >10 MB, `400` empty/binary/corrupt PDF/bad extension; includes `duplicate: true` or `warning` when applicable |
| `POST` | `/api/tools/run_python` | Returns **`403`** unless `ENABLE_CODE_EXEC=1` and Docker is installed |
| `POST` | `/api/chat` | Validates `message` (`1..5000` chars via `MAX_MESSAGE_CHARS`, non-whitespace -> `422`), returns `404` for unknown chat, routes FX pairs deterministically to `fx_rates.py`, streams SSE (`user_saved`, `tool_call`, `tool_result`, `sources`, `approval_required`, `token`, `saved`, `error`, `done`) |

---

## 4. Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama URL |
| `DEFAULT_MODEL` | `qwen2.5:3b` | Default local model |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model for uploads/RAG |
| `OLLAMA_NUM_CTX` | `3072` | Context window size |
| `OLLAMA_NUM_THREAD` | `4` | Physical CPU cores |
| `OLLAMA_MAX_TOKENS` | `1280` | Max generated tokens per reply |
| `OLLAMA_KEEP_ALIVE` | `30m` | Keeps model hot in RAM |
| `MAX_INPUT_TOKEN_BUDGET` | `1600` | Input history budget before rolling summary triggers |
| `MAX_MESSAGE_CHARS` | `5000` | Per-message char limit (~1,250 tokens) to fit `num_ctx=3072` with room for output |
| `AUTO_EMBED_LEARNED` | `0` | Set `1` only with 16 GB+ RAM |
| `ENABLE_CODE_EXEC` | `0` | Set `1` **only** when Docker is installed for container sandboxing |
| `CODE_EXEC_IMAGE` | `python:3.12-alpine` | Docker sandbox image |
| `CLOUD_API_BASE` / `CLOUD_API_KEY` / `CLOUD_MODEL` | `""` | Enables the UI **Cloud** toggle when set |
| `HF_HOME` | *(system default)* | Set to `d:\llm\.hf_cache` to keep dataset cache off `C:` |

---

## 5. Commands

### Run Backend & Frontend
```powershell
# Terminal 1 — Backend
cd d:\llm\backend
d:\llm\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000

# Terminal 2 — Frontend
cd d:\llm\frontend
npm run dev
```

### Run All Tests (`44` pytest + `2` Playwright E2E) & Production Build
```powershell
d:\llm\.venv\Scripts\python.exe -m pytest d:\llm\backend\tests d:\llm\training\01_tiny_llm_scratch\tests -v
cd d:\llm\frontend; npm run build; npm run test:e2e
```

### Train Local TinyGPT
```powershell
$env:HF_HOME = "d:\llm\.hf_cache"
cd d:\llm\training\01_tiny_llm_scratch
d:\llm\.venv\Scripts\python.exe train.py --datasets tinystories,wikitext,alpaca --samples-per-dataset 500 --steps 300
d:\llm\.venv\Scripts\python.exe generate.py --prompt "Once upon a time" --max-tokens 60
```

### Cloud GPU Fine-Tuning (`T3` — Exact Google Colab Steps)
1. Open `https://colab.research.google.com` and click **Upload** -> upload `training/02_cloud_finetune/sft_unsloth.ipynb`.
2. Go to **Runtime -> Change runtime type -> T4 GPU** and click **Save**.
3. Run all cells in `sft_unsloth.ipynb`. It installs `unsloth`/`trl`/`datasets`, fine-tunes `Qwen2.5-1.5B-Instruct` on FineTome + Glaive Tools + Magicoder with `packing=True`, saves `lora_sft_model/`, and exports `gguf_export/*-q4_k_m.gguf`.
4. *(Optional)* Upload and run `training/02_cloud_finetune/dpo_align.ipynb` in the same Colab session to preference-align `lora_sft_model/` and export `gguf_dpo_export/*-q4_k_m.gguf`.
5. Download the `.gguf` file from Colab's **Files** pane to your laptop (e.g. `d:\llm\models\my-assistant.gguf`).
6. Register it in local Ollama:
   ```powershell
   cd d:\llm\training\02_cloud_finetune
   d:\llm\.venv\Scripts\python.exe export_gguf.py --gguf d:\llm\models\my-assistant.gguf --name my-assistant --register
   ```
7. Start the agent UI and select `my-assistant` from the model dropdown.

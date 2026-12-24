# AI Agent & LLM Training Project (Original Hardware-Tailored Blueprint)

> **Note:** This is the original planning blueprint. For current setup, architecture, API, and test documentation, see [README.md](README.md).

A complete, end-to-end project design for building a **ChatGPT / Gemini-style AI Agent** and **training your own LLM**, specifically engineered for your current machine.

---

## 1. Your Hardware Profile & Realistic Strategy

| Component | Your Spec | Impact on LLM & Agent Work |
| :--- | :--- | :--- |
| **CPU** | Intel Core i5-8250U (4C/8T, 1.6–1.8 GHz) | Good for running the web UI, FastAPI backend, RAG, and tiny CPU models. |
| **RAM** | 8.00 GB (7.84 GB usable) | **Primary bottleneck.** Windows 10/11 uses ~2.5–3.5 GB idle, leaving ~4.5 GB free. |
| **GPU** | Intel UHD Graphics 620 (128 MB) | No CUDA / discrete VRAM. All local ML runs on CPU. |
| **Storage** | ~209 GB free (of 477 GB) | Plenty of space for code, small datasets, and 1B–3B quantized models. |

### The Recommended Hybrid Strategy
Because 8 GB RAM + CPU cannot train or run large (7B+) models locally without freezing, this project splits the work smartly:

1. **Local Machine (Your Laptop):**
   * Runs the full **Agent Platform** (Web UI, Streaming API, Memory, RAG, Web Search, Tools).
   * Trains a **Tiny LLM from scratch (~5M–15M parameters)** on CPU in PyTorch so you learn every detail of tokenizers, transformers, and training loops.
   * Runs **1B–1.5B quantized models** locally via `Ollama` / `llama.cpp` (uses ~1.5–2 GB RAM).
2. **Free Cloud GPUs (Google Colab / Kaggle):**
   * Fine-tunes a **real 3B–7B open-weight LLM** (e.g., `Qwen2.5-3B` or `Llama-3.2-3B`) using **QLoRA + Unsloth** on a free T4 (16 GB VRAM) GPU.
   * Exports the trained model to **GGUF (`Q4_K_M`)** so you can download and run the 1.5B–3B version on your laptop—or host it via API.

---

## 2. Project Architecture

```text
+-------------------------------------------------------------------+
|                     Frontend (Next.js / Vite)                     |
|   Streaming Chat UI • Markdown & Code Blocks • File Upload (PDF)  |
+---------------------------------+---------------------------------+
                                  | HTTP / SSE (Server-Sent Events)
                                  v
+-------------------------------------------------------------------+
|                   Backend Agent (FastAPI - Python)                |
|  • Conversation Manager (SQLite)                                  |
|  • ReAct / Tool-Calling Agent Loop                                |
|  • Tools:                                                         |
|      1. Web Search (DuckDuckGo - no API key needed)               |
|      2. Local RAG (ChromaDB / FAISS + sentence-transformers)      |
|      3. Python Code Runner (Subprocess with timeout)              |
+---------------------------------+---------------------------------+
                                  | OpenAI-compatible API
          +-----------------------+-----------------------+
          v                                               v
[ Local Inference (Ollama) ]               [ Cloud Inference (Optional) ]
  qwen2.5:1.5b / llama3.2:1b                 Groq / Gemini / OpenRouter
  (~1.5 - 2.0 GB RAM)                        (0 MB local RAM, instant)
```

---

## 3. Repository Structure

```text
./
├── BLUEPRINT.md                  # This project blueprint (current guide: README.md)
├── training/
│   ├── 01_tiny_llm_scratch/      # Train a ~10M param GPT from scratch on your CPU
│   │   ├── tokenizer.py          # BPE tokenizer training (tiktoken / tokenizers)
│   │   ├── model.py              # Decoder-only Transformer (RoPE, RMSNorm, SwiGLU)
│   │   ├── train.py              # Pretraining loop on TinyStories / custom text
│   │   └── generate.py           # Text generation script
│   └── 02_cloud_finetune/        # Notebooks & scripts for Google Colab / Kaggle (T4 GPU)
│       ├── sft_unsloth.ipynb     # Supervised Fine-Tuning (ChatML + Tool Use)
│       ├── dpo_align.ipynb       # Alignment (Direct Preference Optimization)
│       └── export_gguf.py        # Quantize & export to Q4_K_M GGUF for local Ollama
├── backend/                      # Lightweight FastAPI Agent Server
│   ├── app/
│   │   ├── main.py               # FastAPI app + SSE streaming endpoint
│   │   ├── agent.py              # ReAct loop (Think -> Tool -> Observe -> Answer)
│   │   ├── llm_client.py         # Unified client (switches between Ollama & Cloud APIs)
│   │   ├── memory.py             # SQLite chat history + sliding window context
│   │   ├── rag.py                # PDF/TXT chunking + FAISS/ChromaDB vector search
│   │   └── tools/
│   │       ├── web_search.py     # DuckDuckGo search tool
│   │       └── code_exec.py      # Sandboxed Python execution tool
│   └── requirements.txt
└── frontend/                     # Lightweight ChatGPT-like Web UI
    ├── src/                      # React / Vite + Tailwind CSS (lighter than Next.js on 8GB RAM)
    └── package.json
```

---

## 4. RAM Budget on Your 8 GB Laptop

To keep Windows responsive while developing and running the agent:

| Process | Estimated RAM | Notes |
| :--- | :--- | :--- |
| Windows 10/11 OS | ~2.8 – 3.2 GB | Close heavy browser tabs while running local models |
| Ollama (`qwen2.5:1.5b` Q4) | ~1.5 – 1.8 GB | Fits comfortably; ~8–15 tokens/sec on i5-8250U |
| FastAPI Backend + RAG | ~0.3 – 0.5 GB | Use `all-MiniLM-L6-v2` (~90 MB) for embeddings |
| Vite/React Frontend + Browser | ~0.8 – 1.2 GB | Use Vite instead of heavy Docker/Next.js stacks |
| **Total** | **~5.5 – 6.7 GB** | Leaves ~1–2 GB headroom (no heavy Docker Desktop!) |

> **Tip:** Avoid running Docker Desktop + PostgreSQL + Qdrant + Next.js simultaneously on 8 GB RAM. Use **SQLite** (built into Python) + **ChromaDB/FAISS** (in-process) + **Vite** for a fast, zero-bloat setup.

---

## 5. LLM Training Roadmap

### Phase 1: Train a Tiny LLM from Scratch (Local CPU)
* **Goal:** Understand how LLMs work internally (tokenization, embeddings, attention, loss, sampling).
* **Model Size:** ~5M–15M parameters (4–6 layers, 256–384 hidden dim, 4–6 heads).
* **Dataset:** `roneneldan/TinyStories` or `WikiText-2` (~20–100 MB text).
* **Training Time on i5-8250U:** ~30–90 minutes for a working demo model.
* **Tech Stack:** `torch` (CPU), `tokenizers`, `datasets`.

### Phase 2: Fine-Tune a Real Assistant Model (Free Cloud GPU)
* **Goal:** Create a genuinely smart, helpful conversational & tool-using model.
* **Platform:** Google Colab (Free T4 16 GB GPU) or Kaggle (30 hrs/week free GPU).
* **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` or `Qwen/Qwen2.5-3B-Instruct` (or `meta-llama/Llama-3.2-1B-Instruct`).
* **Steps:**
  1. **SFT (Supervised Fine-Tuning):** Train with **Unsloth + QLoRA (4-bit)** on instruction + tool-calling datasets (e.g., OpenHermes / Glaive Function Calling) using ChatML format.
  2. **DPO (Alignment):** Train on preference pairs (`chosen` vs `rejected`) using Hugging Face `trl` (`DPOTrainer`) to improve reasoning and reduce hallucinations.
  3. **Export:** Convert LoRA adapters -> merged FP16 -> `Q4_K_M.gguf` and load into **Ollama** on your laptop via a custom `Modelfile`.

---

## 6. Agent Features to Build

1. **Streaming Chat UI:** Token-by-token streaming over Server-Sent Events (SSE), Markdown rendering, syntax-highlighted code blocks with copy button, and conversation sidebar.
2. **Tool Calling (ReAct Loop):**
   * `web_search(query)`: Searches live web via `duckduckgo-search` when the user asks about current events.
   * `run_python(code)`: Runs math/data snippets safely with a strict timeout.
   * `search_docs(query)`: Searches uploaded PDFs/notes using local embeddings.
3. **Persistent Memory:**
   * Stores all conversations and messages in **SQLite**.
   * Summarizes older turns automatically so the small context window (2K–4K tokens) stays fast.
4. **Model Switcher:**
   * Toggle in the UI between your **Local Ollama Model** (offline, private) and a **Cloud API** (when you need heavy reasoning).

---

## 7. Software Prerequisites (To Install Later)

1. **Python 3.11+** (64-bit)
2. **Node.js 20 LTS** (for the React/Vite frontend)
3. **Ollama for Windows** (`https://ollama.com`) — pull a lightweight starter model:
   ```powershell
   ollama pull qwen2.5:1.5b
   ```
4. **Git** (for version control)

---

## 8. Build Milestones

- [ ] **Milestone 1:** Scaffold `training/01_tiny_llm_scratch` and train a tiny GPT on CPU.
- [ ] **Milestone 2:** Scaffold `backend/` (FastAPI + Ollama + SQLite streaming chat).
- [ ] **Milestone 3:** Add Agent Tools (DuckDuckGo Web Search + PDF RAG + Python runner).
- [ ] **Milestone 4:** Build `frontend/` (Vite + React + Tailwind ChatGPT-style UI).
- [ ] **Milestone 5:** Run `training/02_cloud_finetune` on Colab T4, export GGUF, and plug your custom-trained model into the agent.

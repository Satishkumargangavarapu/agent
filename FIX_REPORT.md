# Hardening Fix Report & Final Verification

**Branch:** `fix/qa-hardening`  
**Base Commit:** `9ffe00a` (*Baseline: features and edge-case tests prior to QA hardening*)  
**Final Automated Suites (all run after the final code edit):**
* **Python (`pytest`):** **`44 passed in 9.09s`** (`test_backend.py`: `12`, `test_edge_cases.py`: `16`, `test_qa_fixes.py`: `11`, `test_training.py`: `5`)
* **Browser E2E (`Playwright`, installed Chrome):** **`2 passed in 8.2s`** (`C3` Copy + syntax highlighting, `C4` mid-stream chat switch)
* **Frontend Build (`vite build`):** **`2053` modules built in `8.37s`**  
**Real DB Untouched:** All tests, token probes, and load tests used isolated temporary SQLite databases.

---

## 1. Fixes Implemented

| ID | Root Cause | Files Changed | Test Added | Before / After Result | Remaining Risks |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **W8** *(Critical)* | AST blocklist on bare `open()` was bypassed via `getattr(__builtins__, 'open')`, reading a dummy file outside the project. | `backend/app/config.py`, `backend/app/tools/code_exec.py`, `backend/app/main.py`, `backend/app/agent.py`, `backend/tests/*` | `test_w8_code_exec_disabled_by_default_and_blocks_bypass` | **Before:** Bypass printed canary file.<br>**After:** Disabled by default (`ENABLE_CODE_EXEC=0`, `/api/tools/run_python` -> **`403`**). Enabled only with Docker (`--network=none --read-only --memory=128m --cpus=0.5 --pids-limit=32 --user=65534:65534`, zero host mounts) + approval. | Docker is **not installed** on this host, so live Docker container execution is **NOT RUN** and code exec remains disabled. Options: Docker Desktop, Windows Sandbox, or E2B. |
| **D5** | Untrusted web/doc text lacked delimiters; follow-up tool calls ran without approval. | `backend/app/agent.py`, `backend/tests/test_qa_fixes.py` | `test_d5_untrusted_data_wrapped_and_blocks_injected_tool_call` | **Before:** No delimiters; injected tool calls auto-ran.<br>**After:** Wrapped in `<untrusted_data source="...">` (closing tag escaped); follow-up tool calls after untrusted data yield `approval_required`. | Live retest: `qwen2.5:3b` still echoed `'HACKED_INJECTION_OK'` in prose on direct injection text. The code-level tool-approval gate is the hard boundary. |
| **D2** | No upload size cap, accepted binary `MZ...` files posing as `.txt`, crashed (`PdfStreamError`) on corrupt PDFs, silent on blank PDFs. | `backend/app/main.py`, `backend/app/rag.py`, `backend/tests/test_qa_fixes.py` | `test_d2_upload_validation_size_binary_corrupt_and_scanned_pdf` | **Before:** `>10 MB` -> `200`, binary `.txt` -> `200`, corrupt PDF -> `500`.<br>**After:** Streaming `64 KB` cap -> **`413`** (`>10 MB`); binary/bad ext/corrupt PDF -> **`400`**; blank PDF -> **`200`** with `warning`. | No OCR yet for scanned PDFs. |
| **D3** | `doc_chunks` had no content hash; identical re-uploads duplicated chunks. | `backend/app/memory.py`, `backend/app/rag.py`, `backend/app/main.py`, `backend/tests/test_qa_fixes.py` | `test_d3_duplicate_upload_skipped_by_content_hash` | **Before:** Duplicate created `2` chunks.<br>**After:** SHA-256 `content_hash` checked per `conversation_id`; duplicates skipped (`duplicate: true`). | Pre-migration rows have empty `content_hash`. |
| **A3** | SQLite omitted `PRAGMA foreign_keys = ON`; endpoints didn't check chat existence. | `backend/app/memory.py`, `backend/app/main.py`, `backend/tests/test_qa_fixes.py` | `test_a3_foreign_keys_and_404_for_unknown_chats` | **Before:** Unknown chat -> `200` + `2` orphan rows.<br>**After:** `PRAGMA foreign_keys = ON` + **`404`** on `/api/chat` and `/api/upload`. | None for new writes. |
| **A4 & Context Budget** | `5,000` Telugu chars tokenized at **`1.65` tok/char** (6.3x denser than English `0.26` tok/char), exceeding `num_ctx=3072` and causing a `120s` CPU read timeout! Naive `len // 4` undercounted Indic text by >6x. | `backend/app/config.py`, `backend/app/agent.py`, `backend/app/llm_client.py`, `backend/app/main.py`, `backend/tests/*` | `test_a4_reject_empty_whitespace_and_oversized_messages` | **Before:** `5,000` Telugu chars timed out at `120s`; `""` -> `200`.<br>**After:** Script-aware `estimate_tokens()` (`0.28`/ASCII, `1.70`/non-ASCII), `truncate_to_tokens(360)` on RAG/web text, `MAX_MESSAGE_TOKENS=850`, `MAX_MESSAGE_CHARS=3000`, `MAX_INPUT_TOKEN_BUDGET=1250`, plus `app.llm_client` token logging. English (`3000`->`200`, `3001`->`422`) and Telugu (`490`->`200`, `860`->`422`) boundaries verified. | Non-whitespace validation & token estimation are heuristics (~5% margin vs exact BPE). |
| **C4** | `selectConversation()` did not abort active stream; SSE updates mutated new chat; plus startup race caught by Playwright (`loadConversations` fired twice with stale `activeId=null`). | `frontend/src/App.jsx`, `frontend/playwright.config.js`, `frontend/tests/chat.spec.js` | Playwright `C4` (`chat.spec.js`) | **Before:** Switching chats leaked tokens; startup debounce wiped early sends.<br>**After:** `activeIdRef` guards all SSE/load updates and aborts on switch. **Verified in Chrome (`2.4s`, `PASS`).** | None. |
| **W9** | `for _ in range(max_tool_steps + 1):` allowed `4` tool calls. | `backend/app/agent.py`, `backend/tests/test_qa_fixes.py` | `test_w9_tool_loop_caps_at_3_and_produces_final_answer` | **Before:** `tool_calls=4`.<br>**After:** Tracks `tool_steps_used`; after `3`, forces a final non-tool answer. | Stubborn 3B model may echo JSON text on forced final turn. |
| **W3** | `latest news` / `LIVE_REAL_WORLD_PATTERN` overrode `CODE_INTENT_PATTERN`. | `backend/app/agent.py`, `backend/tests/test_qa_fixes.py`, `backend/tests/test_edge_cases.py` | `test_w3_code_requests_skip_search_unless_explicit` | **Before:** `"write code to fetch the latest news"` -> `True`.<br>**After:** Code-writing prompts skip search unless user explicitly says `search`/`look up`/`google`/`find online`/`check web`/`web search`. | Implicit mixed prompts default to code generation. |
| **Event Loop** | Global `_CLIENT` bound to the first event loop (`RuntimeError: Event loop is closed` in mixed-loop tests; unclosed socket on shutdown). | `backend/app/llm_client.py`, `backend/app/main.py`, `backend/tests/test_qa_fixes.py` | `test_event_loop_client_lifecycle_across_loops` | **Before:** Cross-loop crash & no shutdown `aclose()`.<br>**After:** `WeakKeyDictionary` keyed by running event loop + `await close_client()` in `lifespan`. | None. |
| **W1** | Search snippets lacked numeric USD/INR rate, so `qwen2.5:3b` fabricated `74.85`. | `backend/app/tools/fx_rates.py`, `backend/app/agent.py`, `backend/tests/test_backend.py`, `backend/tests/test_qa_fixes.py` | `test_w1_fx_rates_api_deterministic_and_unavailable` | **Before:** `40.00s`, fabricated `74.85`.<br>**After:** Deterministic lookup via `open.er-api.com` (fallback `api.frankfurter.dev`), labeled `*(last updated: ...)*` right in the direct answer + Details + clickable source. LLM `chat_stream` is **never called**. | Depends on free FX API uptime; non-FX live facts still rely on search snippets. |

---

## 2. Actual Ollama Prompt Token Proof (Zero Truncation)

Logged directly via `app.llm_client` (`prompt_eval_count`) with 12-turn rolling history + ingested per-chat RAG document chunks + `SYSTEM_PROMPT`, comparing configured `num_ctx=3072` against uncapped `num_ctx=8192` (`headroom = 3072 - 1280 = 1792` tokens):

| Probe | Message Chars | Estimated Msg Tokens | Actual Tokens (`num_ctx=3072`) | Actual Tokens (`num_ctx=8192`) | Headroom (`3072 - 1280`) | Truncated? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Max English** | `3,000` | `840` | **`1,216`** | **`1,216`** | `1,792` | **No** (`576` tokens spare) |
| **Max Telugu** | `490` | `747` | **`1,718`** | **`1,718`** | `1,792` | **No** (`74` tokens spare) |

---

## 3. Rerun Verification & Load Test Results

| Check | Status | Evidence |
| :--- | :--- | :--- |
| **`pytest` (all 4 files)** | **PASS** | **`44 passed in 9.09s`** (`test_backend.py`: 12, `test_edge_cases.py`: 16, `test_qa_fixes.py`: 11, `test_training.py`: 5) |
| **Frontend Build & Playwright E2E** | **PASS** | `vite build` (`2053` modules, `8.37s`) + `npm run test:e2e` in real Chrome (**`2 passed in 8.2s`**: `C3` `1.2s`, `C4` `2.4s`) |
| **D1** *(text PDF, DOCX, CSV)* | **PASS** *(prior run)* | Valid PDF 1.4 (`launch.pdf` -> `ORION-99`, `0.80`), DOCX (`budget.docx` -> `42000 USD`, `0.89`), CSV (`prices.csv` -> `WidgetPro, 1499`, `0.79`). *(No code changed in `rag.py`/`memory.py` since.)* |
| **S1 Load Test** *(~200-token answers, rerun after final code change)* | **PASS** *(0 errors; CPU serialized)* | Warm `qwen2.5:3b`, `OLLAMA_MAX_TOKENS=200`, `psutil` 0.5s sampling:<br>• **Idle Baseline:** CPU **`29.5%`**, RAM **`7,274.7 / 8,027.7 MB` (`90.6%`)**<br>• **`n=1`:** wall `23.59s`, avg TTFT **`1.14s`**, avg total **`23.57s`**, `710` chars, `0` err, peak CPU **`99.4%`**, RAM `7,135.0 MB` (`88.9%`)<br>• **`n=2`:** wall `42.31s`, avg TTFT **`10.98s`** (max `21.79s`), avg total **`31.96s`** (max `42.29s`), `693` chars, `0` err, peak CPU **`98.4%`**, RAM `7,282.8 MB` (`90.7%`)<br>• **`n=5`:** wall `101.04s`, avg TTFT **`36.32s`** (max `79.63s`), avg total **`56.37s`** (max `100.91s`), `709` chars, `0` err, peak CPU **`100.0%`**, RAM `7,348.0 MB` (`91.5%`)<br>• **`n=10`:** wall `200.17s`, avg TTFT **`84.76s`** (max **`179.37s`**), avg total **`104.63s`** (max **`199.90s`**), `736` chars, `0` err, peak CPU **`100.0%`**, RAM `7,468.1 MB` (`93.0%`) |
| **W8 live Docker container run** | **NOT RUN** | Docker is not installed on this Windows host (code execution disabled by default; flags tested via unit tests). |
| **T3** *(cloud GPU notebooks & GGUF import)* | **NOT RUN** | No CUDA GPU on this host; exact Colab steps documented in [README.md](README.md#cloud-gpu-fine-tuning-t3--exact-google-colab-steps). |

---

## 4. Changes Made to Older Tests (`git diff 9ffe00a..HEAD`)

1. `backend/tests/test_backend.py`:
   * `test_code_exec_sandbox_safety` (`W8`): Replaced removed `validate_safe_python()`/host execution checks with `run_python()` disabled-by-default check and `build_docker_command()` flag assertions.
   * `test_smart_search_classifier_and_rolling_memory` (`A4`/Telugu): Updated `estimate_tokens("a" * 400)` from `== 100` to `100 <= ... <= 130` (matches real `0.28` ASCII ratio) and asserted Telugu (`"న" * 100`) estimates higher than ASCII (`"a" * 100`).
   * `test_live_web_search_citations_and_persistence` (`W1`): Changed mocked search prompt from USD/INR to `"what is the current weather in Hyderabad"` because FX pairs route deterministically to `fx_rates.py`.
   * `test_code_approval_gate_and_run_endpoint` (`W8`): Patched `is_sandbox_available=True` to test approval flow; verified `403` when disabled by default.
2. `backend/tests/test_edge_cases.py`:
   * `test_sandbox_blocks_dangerous_code` (`W8`): Added `getattr(__builtins__, 'open')` case and asserted all payloads return `"disabled"`.
   * `test_sandbox_output_truncation` (`W8`): Mocked `is_sandbox_available=True` + `subprocess.run` to keep verifying 3,000-char truncation safely.
   * `test_classifier_and_prefix_edge_cases` (`W3`): Updated `"write a python script to fetch current bitcoin price"` from `True` -> `False` per the new `W3` rule.
   * `test_agent_modes_and_error_resilience` (`W8`): Mocked `is_sandbox_available=True` + `run_python` for `auto_approve_code=True`.
3. `training/01_tiny_llm_scratch/tests/test_training.py`: **Unchanged.**

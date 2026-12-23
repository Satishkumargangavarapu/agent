"""Sandboxed Python subprocess runner with strict timeout."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import tempfile
from pathlib import Path


def _run_sync(code: str, timeout_s: int = 5) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        script_path = Path(f.name)

    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = (proc.stdout or "") + (f"\n[stderr]\n{proc.stderr}" if proc.stderr else "")
        out = out.strip() or "(no output)"
        return out[:3000]
    except subprocess.TimeoutExpired:
        return f"Execution timed out after {timeout_s}s."
    except Exception as exc:
        return f"Execution error: {exc}"
    finally:
        script_path.unlink(missing_ok=True)


async def run_python(code: str) -> str:
    return await asyncio.to_thread(_run_sync, code)

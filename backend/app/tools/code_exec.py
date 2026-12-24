"""Safer sandboxed Python subprocess runner with AST import restrictions and timeout."""

from __future__ import annotations

import ast
import asyncio
import subprocess
import sys
import tempfile
from pathlib import Path

BLOCKED_MODULES = {
    "os",
    "sys",
    "subprocess",
    "shutil",
    "socket",
    "urllib",
    "http",
    "requests",
    "httpx",
    "pathlib",
    "ctypes",
    "winreg",
    "multiprocessing",
    "threading",
    "signal",
}
BLOCKED_CALLS = {"open", "eval", "exec", "compile", "__import__", "input"}


def validate_safe_python(code: str) -> str | None:
    """Reject obviously dangerous imports/calls before running user-approved snippets."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BLOCKED_MODULES:
                    return f"Blocked import '{root}' in sandbox."
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in BLOCKED_MODULES:
                return f"Blocked import '{root}' in sandbox."
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BLOCKED_CALLS:
                return f"Blocked call '{node.func.id}()' in sandbox."
    return None


def _run_sync(code: str, timeout_s: int = 5) -> str:
    violation = validate_safe_python(code)
    if violation:
        return f"Sandbox rejected code: {violation}"

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        script_path = Path(f.name)

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={"PYTHONIOENCODING": "utf-8"},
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

"""Python execution tool: DISABLED by default unless a real Docker sandbox is enabled."""

from __future__ import annotations

import asyncio
import shutil
import subprocess

from ..config import CODE_EXEC_IMAGE, ENABLE_CODE_EXEC

MAX_OUTPUT_CHARS = 3000
SANDBOX_TIMEOUT_S = 5


def is_sandbox_available() -> bool:
    """True only when explicitly enabled AND Docker is installed for container isolation."""
    return bool(ENABLE_CODE_EXEC and shutil.which("docker"))


def build_docker_command() -> list[str]:
    """Container command with no network, read-only rootfs, no host mounts, and resource caps."""
    return [
        "docker",
        "run",
        "--rm",
        "-i",
        "--network=none",
        "--read-only",
        "--memory=128m",
        "--cpus=0.5",
        "--pids-limit=32",
        "--user=65534:65534",
        CODE_EXEC_IMAGE,
        "python",
        "-I",
        "-",
    ]


def _run_sync(code: str, timeout_s: int = SANDBOX_TIMEOUT_S) -> str:
    if not is_sandbox_available():
        return (
            "Code execution is disabled because no OS/container sandbox (Docker) is configured. "
            "Set ENABLE_CODE_EXEC=1 with Docker installed to enable isolated execution."
        )

    try:
        proc = subprocess.run(
            build_docker_command(),
            input=code,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={"PYTHONIOENCODING": "utf-8"},
        )
        out = (proc.stdout or "") + (f"\n[stderr]\n{proc.stderr}" if proc.stderr else "")
        out = out.strip() or "(no output)"
        return out[:MAX_OUTPUT_CHARS]
    except subprocess.TimeoutExpired:
        return f"Execution timed out after {timeout_s}s."
    except Exception as exc:
        return f"Execution error: {exc}"


async def run_python(code: str) -> str:
    return await asyncio.to_thread(_run_sync, code)

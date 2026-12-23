"""Helper to generate an Ollama Modelfile and register a local GGUF model."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess


MODELFILE_TEMPLATE = """FROM {gguf_path}
PARAMETER temperature 0.7
PARAMETER num_ctx 4096
SYSTEM \"\"\"You are a helpful, accurate AI assistant with access to web search, document search, and Python execution tools.\"\"\"
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an Ollama Modelfile and import a GGUF model.")
    parser.add_argument("--gguf", type=Path, required=True, help="Path to exported .gguf file")
    parser.add_argument("--name", type=str, default="my-assistant", help="Ollama model name")
    parser.add_argument("--register", action="store_true", help="Run `ollama create` immediately")
    args = parser.parse_args()

    gguf_abs = args.gguf.resolve()
    if not gguf_abs.exists():
        raise FileNotFoundError(f"GGUF file not found: {gguf_abs}")

    modelfile_path = gguf_abs.parent / "Modelfile"
    modelfile_path.write_text(MODELFILE_TEMPLATE.format(gguf_path=gguf_abs), encoding="utf-8")
    print(f"Wrote {modelfile_path}")

    if args.register:
        subprocess.run(["ollama", "create", args.name, "-f", str(modelfile_path)], check=True)
        print(f"Registered Ollama model '{args.name}'. Run: ollama run {args.name}")


if __name__ == "__main__":
    main()

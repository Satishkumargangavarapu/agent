"""Generate text from a trained TinyGPT checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch
import torch.nn.functional as F

from model import TinyGPT, TinyGPTConfig
from tokenizer import DEFAULT_TOKENIZER_PATH, load_tokenizer

DEFAULT_CKPT = Path(__file__).parent / "checkpoints" / "tiny_gpt.pt"


@torch.no_grad()
def generate_text(
    prompt: str,
    ckpt_path: Path = DEFAULT_CKPT,
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 40,
) -> str:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = TinyGPTConfig(**ckpt["config"])
    model = TinyGPT(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    tokenizer = load_tokenizer(tokenizer_path)
    idx = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -cfg.max_seq_len :]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-5)

        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")

        probs = F.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_tok], dim=1)

    return tokenizer.decode(idx[0].tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with TinyGPT.")
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    print(generate_text(args.prompt, max_new_tokens=args.max_tokens, temperature=args.temperature))


if __name__ == "__main__":
    main()

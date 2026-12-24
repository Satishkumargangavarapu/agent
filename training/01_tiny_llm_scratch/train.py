"""Pretrain TinyGPT on CPU with multi-dataset mixing and zero-padding sequence packing."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import random
import time
import torch
from tqdm import tqdm

from model import TinyGPT, TinyGPTConfig
from tokenizer import DEFAULT_TOKENIZER_PATH, load_tokenizer, train_bpe_tokenizer

CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"

BUILTIN_FALLBACK_TEXTS = [
    "Once upon a time, a curious developer built a small language model on a laptop.",
    "Transformers predict the next token using causal self-attention and rotary embeddings.",
    "<|user|> What is 2 + 2? <|assistant|> 2 + 2 equals 4.",
    "<|user|> How do I reduce LLM latency? <|assistant|> Use streaming, smaller context windows, and quantized weights.",
    "Python is a high-level programming language used for web backends, data science, and AI.",
]


def _load_tinystories(limit: int) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("roneneldan/TinyStories", split=f"train[:{limit}]")
    return [row["text"].strip() for row in ds if row.get("text")]


def _load_wikitext(limit: int) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=f"train[:{limit}]")
    return [row["text"].strip() for row in ds if row.get("text") and len(row["text"].strip()) > 40]


def _load_alpaca(limit: int) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("tatsu-lab/alpaca", split=f"train[:{limit}]")
    out: list[str] = []
    for row in ds:
        instr = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        ans = (row.get("output") or "").strip()
        if instr and ans:
            prompt = f"{instr}\n{inp}".strip()
            out.append(f"<|user|> {prompt} <|assistant|> {ans}")
    return out


def load_multi_dataset_texts(
    input_file: Path | None,
    datasets_list: list[str],
    samples_per_dataset: int,
) -> list[str]:
    if input_file is not None:
        text = input_file.read_text(encoding="utf-8")
        return [line.strip() for line in text.splitlines() if line.strip()]

    loaders = {
        "tinystories": _load_tinystories,
        "wikitext": _load_wikitext,
        "alpaca": _load_alpaca,
    }

    combined: list[str] = []
    for name in datasets_list:
        loader = loaders.get(name.strip().lower())
        if not loader:
            continue
        try:
            print(f"Loading dataset '{name}' (up to {samples_per_dataset} samples)...")
            items = loader(samples_per_dataset)
            combined.extend(items)
            print(f"  -> loaded {len(items)} samples from '{name}'")
        except Exception as exc:
            print(f"  -> skipped '{name}' ({exc})")

    if not combined:
        print("Using built-in multi-domain fallback corpus.")
        combined = BUILTIN_FALLBACK_TEXTS * 200

    # Deduplicate and shuffle to avoid wasting tokens on repeated examples
    unique = list(dict.fromkeys(combined))
    random.Random(42).shuffle(unique)
    return unique


def pack_token_stream(texts: list[str], tokenizer) -> torch.Tensor:
    """Pack all texts into one contiguous token stream separated by EOS (0% padding waste)."""
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    ids: list[int] = []
    for text in texts:
        text = text.strip()
        if not text:
            continue
        encoded = tokenizer.encode(text).ids
        if encoded:
            ids.extend(encoded)
            if eos_id is not None:
                ids.append(eos_id)
    return torch.tensor(ids, dtype=torch.long)


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = max(1, len(data) - seq_len - 1)
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[i : i + seq_len] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + seq_len] for i in ix])
    return x, y


@torch.no_grad()
def estimate_val_loss(model: TinyGPT, val_data: torch.Tensor, batch_size: int, seq_len: int) -> float:
    model.eval()
    losses = []
    for _ in range(5):
        xb, yb = get_batch(val_data, batch_size, seq_len)
        _, loss = model(xb, yb)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain TinyGPT with multi-dataset token packing.")
    parser.add_argument("--input", type=Path, default=None, help="Optional local UTF-8 text file")
    parser.add_argument(
        "--datasets",
        type=str,
        default="tinystories,wikitext,alpaca",
        help="Comma-separated datasets: tinystories,wikitext,alpaca",
    )
    parser.add_argument("--samples-per-dataset", type=int, default=1500)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--vocab-size", type=int, default=4096)
    args = parser.parse_args()

    texts = load_multi_dataset_texts(
        args.input,
        [d for d in args.datasets.split(",") if d.strip()],
        args.samples_per_dataset,
    )

    if DEFAULT_TOKENIZER_PATH.exists():
        tokenizer = load_tokenizer(DEFAULT_TOKENIZER_PATH)
    else:
        tokenizer = train_bpe_tokenizer(texts, vocab_size=args.vocab_size, save_path=DEFAULT_TOKENIZER_PATH)

    tokens = pack_token_stream(texts, tokenizer)
    split_idx = int(len(tokens) * 0.9)
    train_tokens, val_tokens = tokens[:split_idx], tokens[split_idx:]
    if len(train_tokens) < args.seq_len + 2 or len(val_tokens) < args.seq_len + 2:
        raise ValueError("Token stream too small for the requested --seq-len.")

    cfg = TinyGPTConfig(
        vocab_size=tokenizer.get_vocab_size(),
        max_seq_len=args.seq_len,
    )
    model = TinyGPT(cfg)
    print(
        f"TinyGPT ({model.count_parameters() / 1e6:.2f}M params) | "
        f"Packed tokens: {len(tokens):,} (0% padding waste)"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    warmup_steps = max(1, int(args.steps * 0.1))
    best_val = float("inf")
    start = time.time()

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINT_DIR / "tiny_gpt.pt"

    model.train()
    pbar = tqdm(range(1, args.steps + 1), desc="Training")
    for step in pbar:
        if step <= warmup_steps:
            lr = args.lr * (step / warmup_steps)
        else:
            progress = (step - warmup_steps) / max(1, args.steps - warmup_steps)
            lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = lr

        xb, yb = get_batch(train_tokens, args.batch_size, args.seq_len)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 25 == 0 or step == args.steps:
            val_loss = estimate_val_loss(model, val_tokens, args.batch_size, args.seq_len)
            pbar.set_postfix(train=f"{loss.item():.3f}", val=f"{val_loss:.3f}", lr=f"{lr:.1e}")
            if val_loss < best_val:
                best_val = val_loss
                torch.save({"config": asdict(cfg), "model_state": model.state_dict()}, ckpt_path)

    print(f"Finished in {time.time() - start:.1f}s. Best val_loss={best_val:.4f} -> {ckpt_path}")


if __name__ == "__main__":
    main()

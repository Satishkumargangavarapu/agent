"""Train or load a lightweight BPE tokenizer for TinyGPT."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer

SPECIAL_TOKENS = ["<|pad|>", "<|endoftext|>", "<|user|>", "<|assistant|>"]
DEFAULT_TOKENIZER_PATH = Path(__file__).parent / "checkpoints" / "tokenizer.json"


def train_bpe_tokenizer(
    texts: Iterable[str],
    vocab_size: int = 4096,
    save_path: Path = DEFAULT_TOKENIZER_PATH,
) -> Tokenizer:
    """Train a byte-level BPE tokenizer from an iterable of text strings."""
    tokenizer = Tokenizer(BPE(unk_token="<|endoftext|>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(save_path))
    return tokenizer


def load_tokenizer(path: Path = DEFAULT_TOKENIZER_PATH) -> Tokenizer:
    """Load a previously trained tokenizer from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Tokenizer not found at {path}. Run tokenizer.py first.")
    return Tokenizer.from_file(str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer on a text file.")
    parser.add_argument("--input", type=Path, required=True, help="Path to UTF-8 text corpus")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--output", type=Path, default=DEFAULT_TOKENIZER_PATH)
    args = parser.parse_args()

    def line_iter() -> Iterable[str]:
        with args.input.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield line

    tok = train_bpe_tokenizer(line_iter(), vocab_size=args.vocab_size, save_path=args.output)
    print(f"Saved tokenizer (vocab_size={tok.get_vocab_size()}) to {args.output}")


if __name__ == "__main__":
    main()

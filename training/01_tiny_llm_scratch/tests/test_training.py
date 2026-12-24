"""Test suite for TinyGPT architecture, BPE tokenizer, and token packing."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys
import torch

TRAIN_DIR = Path(__file__).resolve().parent.parent
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from generate import generate_text  # noqa: E402
from model import RMSNorm, TinyGPT, TinyGPTConfig, apply_rope, precompute_rope_freqs  # noqa: E402
from tokenizer import load_tokenizer, train_bpe_tokenizer  # noqa: E402
from train import get_batch, pack_token_stream  # noqa: E402


def test_rmsnorm_and_rope_shapes():
    norm = RMSNorm(16)
    x = torch.randn(2, 8, 16)
    out = norm(x)
    assert out.shape == x.shape

    freqs = precompute_rope_freqs(head_dim=8, max_seq_len=16)
    q = torch.randn(2, 4, 8, 8)
    k = torch.randn(2, 4, 8, 8)
    q_rot, k_rot = apply_rope(q, k, freqs)
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape


def test_tiny_gpt_forward_and_loss():
    cfg = TinyGPTConfig(vocab_size=128, max_seq_len=32, dim=32, n_layers=2, n_heads=4)
    model = TinyGPT(cfg)
    assert model.count_parameters() > 0

    xb = torch.randint(0, cfg.vocab_size, (2, 16))
    yb = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(xb, yb)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)


def test_tokenizer_packing_and_generation(tmp_path: Path):
    tok_path = tmp_path / "tok.json"
    texts = [
        "Once upon a time a small model learned to write stories.",
        "<|user|> Hello <|assistant|> Hi there!",
    ] * 10

    tok = train_bpe_tokenizer(texts, vocab_size=200, save_path=tok_path)
    loaded = load_tokenizer(tok_path)
    assert loaded.get_vocab_size() == tok.get_vocab_size()

    packed = pack_token_stream(texts[:2], loaded)
    assert packed.ndim == 1
    assert len(packed) > 4

    x, y = get_batch(packed, batch_size=2, seq_len=4)
    assert x.shape == (2, 4)
    assert y.shape == (2, 4)

    cfg = TinyGPTConfig(vocab_size=loaded.get_vocab_size(), max_seq_len=32, dim=32, n_layers=2, n_heads=4)
    model = TinyGPT(cfg)
    ckpt_path = tmp_path / "tiny_gpt.pt"
    torch.save({"config": asdict(cfg), "model_state": model.state_dict()}, ckpt_path)

    out = generate_text("Once", ckpt_path=ckpt_path, tokenizer_path=tok_path, max_new_tokens=6)
    assert isinstance(out, str) and len(out) > 0


def test_causal_masking_and_seq_boundaries():
    cfg = TinyGPTConfig(vocab_size=64, max_seq_len=16, dim=16, n_layers=2, n_heads=2, dropout=0.0)
    model = TinyGPT(cfg)
    model.eval()

    # Minimum length = 1 and maximum length = max_seq_len
    logits_min, _ = model(torch.tensor([[5]]))
    assert logits_min.shape == (1, 1, 64)

    x1 = torch.randint(0, 64, (1, 16))
    x2 = x1.clone()
    x2[0, 10:] = (x2[0, 10:] + 1) % 64  # mutate future tokens only

    with torch.no_grad():
        l1, _ = model(x1)
        l2, _ = model(x2)
    # Causal invariant: tokens at positions 0..9 must be identical regardless of future tokens
    assert torch.allclose(l1[:, :10, :], l2[:, :10, :], atol=1e-5)


def test_pack_token_stream_skips_empty(tmp_path: Path):
    tok_path = tmp_path / "tok2.json"
    tok = train_bpe_tokenizer(["alpha beta", "gamma delta"] * 5, vocab_size=128, save_path=tok_path)
    eos_id = tok.token_to_id("<|endoftext|>")
    packed = pack_token_stream(["alpha", "", "   ", "beta"], tok)
    assert packed.tolist().count(eos_id) == 2

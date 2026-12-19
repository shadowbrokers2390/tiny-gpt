"""Checks for the tokenizer and the model. Run: python tests/test_model.py"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import GPT, CharTokenizer, Config  # noqa: E402
from train import PRESETS, lr_at  # noqa: E402


def small_model():
    torch.manual_seed(0)
    return GPT(Config(vocab_size=10, block_size=8, n_layer=2, n_head=2, n_embd=16, dropout=0.0)).eval()


def test_tokenizer_round_trip():
    tok = CharTokenizer("hello world")
    assert tok.decode(tok.encode("hello")) == "hello"
    assert tok.encode("hz") == tok.encode("h")  # unseen characters are dropped


def test_shapes_and_starting_loss():
    model = small_model()
    idx = torch.randint(0, 10, (3, 8))
    logits, loss = model(idx, idx)
    assert logits.shape == (3, 8, 10)
    # an untrained model guesses about evenly, so loss starts near ln(vocab size)
    assert abs(loss.item() - math.log(10)) < 0.5, loss.item()


def test_no_peeking_at_the_future():
    model = small_model()
    a = torch.randint(0, 10, (1, 8))
    b = a.clone()
    b[0, 5] = (a[0, 5] + 1) % 10  # change only position 5
    la, _ = model(a)
    lb, _ = model(b)
    assert torch.allclose(la[0, :5], lb[0, :5])  # earlier positions can't see the change
    assert not torch.allclose(la[0, 5:], lb[0, 5:])


def test_generate_length():
    model = small_model()
    out = model.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=20, top_k=3)
    assert out.shape == (1, 21)  # can run past block_size by cropping the context


def test_preset_sizes():
    expected_millions = {"small": 0.82, "medium": 4.82, "large": 10.77, "xl": 25.38, "xxl": 85.50}
    for name, p in PRESETS.items():
        cfg = Config(vocab_size=65, block_size=p["block"], n_layer=p["layers"], n_head=p["heads"], n_embd=p["embd"])
        millions = GPT(cfg).num_params() / 1e6
        assert abs(millions - expected_millions[name]) < 0.05, (name, millions)


def test_lr_schedule():
    assert abs(lr_at(0, 1.0, 1000) - 0.01) < 1e-9  # warming up
    assert abs(lr_at(100, 1.0, 1000) - 1.0) < 1e-9  # peak right after warmup
    assert abs(lr_at(1000, 1.0, 1000) - 0.1) < 1e-9  # ends at a tenth
    assert lr_at(300, 1.0, 1000) > lr_at(600, 1.0, 1000)  # keeps falling


if __name__ == "__main__":
    test_tokenizer_round_trip()
    test_shapes_and_starting_loss()
    test_no_peeking_at_the_future()
    test_generate_length()
    test_preset_sizes()
    test_lr_schedule()
    print("all checks passed")

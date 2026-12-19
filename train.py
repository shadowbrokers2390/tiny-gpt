"""Train the model on data/input.txt. Saves the best checkpoint to out/ckpt.pt and losses to out/log.csv."""
import argparse
import csv
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

from model import GPT, CharTokenizer, Config

ROOT = Path(__file__).parent

# Parameter counts are for the Shakespeare vocabulary (65 characters).
PRESETS = {
    "small":  dict(layers=4, heads=4, embd=128, block=128, batch=32, dropout=0.1, lr=1e-3, iters=3000),  # ~0.8M
    "medium": dict(layers=6, heads=8, embd=256, block=256, batch=32, dropout=0.2, lr=1e-3, iters=5000),  # ~4.8M
    "large":  dict(layers=6, heads=6, embd=384, block=256, batch=64, dropout=0.2, lr=1e-3, iters=5000),  # ~10.8M
    "xl":     dict(layers=8, heads=8, embd=512, block=256, batch=64, dropout=0.2, lr=6e-4, iters=8000),  # ~25M
    "xxl":    dict(layers=12, heads=12, embd=768, block=512, batch=16, dropout=0.1, lr=3e-4, iters=10000),  # ~85M
}


def lr_at(step, max_lr, total, warmup=100):
    """Ramp up for the first steps, then ease down to a tenth of max_lr. Bigger models train more stably this way."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return max_lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_batch(data, block_size, batch_size, device):
    """Random chunks of text (x) and the same chunks shifted one character ahead (y): the answers."""
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits, args, device, amp):
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = []
        for _ in range(args.eval_iters):
            with amp():
                losses.append(model(*get_batch(data, args.block, args.batch, device))[1].item())
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=str(ROOT / "data" / "input.txt"))
    p.add_argument("--size", choices=PRESETS, default="small", help="model size preset; flags below override it")
    p.add_argument("--iters", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--block", type=int)
    p.add_argument("--layers", type=int)
    p.add_argument("--heads", type=int)
    p.add_argument("--embd", type=int)
    p.add_argument("--dropout", type=float)
    p.add_argument("--lr", type=float)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-iters", type=int, default=50)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    for key, value in PRESETS[args.size].items():
        if getattr(args, key) is None:
            setattr(args, key, value)

    torch.manual_seed(args.seed)
    device = pick_device()
    text = Path(args.data).read_text(encoding="utf-8")
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    splits = {"train": data[:n], "val": data[n:]}  # the model never trains on the last 10%
    if len(splits["val"]) <= args.block:
        raise SystemExit(f"not enough text: need well over {args.block * 10} characters")

    cfg = Config(vocab_size=len(tok.chars), block_size=args.block, n_layer=args.layers,
                 n_head=args.heads, n_embd=args.embd, dropout=args.dropout)
    model = GPT(cfg).to(device)
    # half precision on NVIDIA GPUs: roughly 2-3x faster and half the memory
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def amp():
        return torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()

    print(f"size {args.size}: {model.num_params() / 1e6:.2f}M parameters, vocab {cfg.vocab_size}, "
          f"training on {device}{' with mixed precision' if use_amp else ''}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

    out_dir = ROOT / "out"
    out_dir.mkdir(exist_ok=True)
    best = float("inf")
    start = time.time()
    with open(out_dir / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["step", "train_loss", "val_loss"])
        for step in range(args.iters + 1):
            if step % args.eval_every == 0 or step == args.iters:
                losses = estimate_loss(model, splits, args, device, amp)
                log.writerow([step, f"{losses['train']:.4f}", f"{losses['val']:.4f}"])
                f.flush()
                print(f"step {step:5d}  train {losses['train']:.3f}  val {losses['val']:.3f}  ({time.time() - start:.0f}s)")
                if losses["val"] < best:
                    best = losses["val"]
                    torch.save({"model": model.state_dict(), "config": asdict(cfg), "chars": tok.chars},
                               out_dir / "ckpt.pt")
            if step == args.iters:
                break
            for group in opt.param_groups:
                group["lr"] = lr_at(step, args.lr, args.iters)
            with amp():
                _, loss = model(*get_batch(splits["train"], args.block, args.batch, device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)  # so clipping sees the real gradient sizes
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

    print(f"best val loss {best:.3f}, saved to {out_dir / 'ckpt.pt'}")


if __name__ == "__main__":
    main()

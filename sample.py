"""Generate text from a trained checkpoint."""
import argparse
from pathlib import Path

import torch

from model import GPT, CharTokenizer, Config
from train import pick_device

ROOT = Path(__file__).parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt", default="", help="text to start from")
    p.add_argument("--tokens", type=int, default=500, help="how many characters to generate")
    p.add_argument("--temperature", type=float, default=0.8, help="lower = safer, higher = wilder")
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--ckpt", default=str(ROOT / "out" / "ckpt.pt"))
    args = p.parse_args()
    if args.temperature <= 0:
        raise SystemExit("--temperature must be above 0")

    device = pick_device()
    ckpt = torch.load(args.ckpt, map_location=device)
    model = GPT(Config(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    tok = CharTokenizer(ckpt["chars"])

    ids = tok.encode(args.prompt)
    if len(ids) < len(args.prompt):
        print("(some prompt characters never appeared in the training text and were skipped)")
    if not ids:
        ids = tok.encode("\n") or [0]
    out = model.generate(torch.tensor([ids], device=device), args.tokens, args.temperature, args.top_k)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()

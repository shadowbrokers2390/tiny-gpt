"""Put training text in data/input.txt: Tiny Shakespeare by default, or any .txt file you give it."""
import argparse
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT = Path(__file__).parent / "data" / "input.txt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", help="use your own .txt file instead of Tiny Shakespeare")
    args = parser.parse_args()

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    else:
        print(f"downloading {URL}")
        with urllib.request.urlopen(URL, timeout=60) as resp:
            text = resp.read().decode("utf-8")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"saved {len(text):,} characters ({len(set(text))} different ones) to {OUT}")


if __name__ == "__main__":
    main()

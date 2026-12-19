"""Put training text in data/input.txt: a built-in dataset, or any .txt file you give it."""
import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

DATASETS = {
    # ~1 MB of Shakespeare's plays: good for small and medium
    "shakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    # the first 100 MB of English Wikipedia: enough text for large, xl and xxl
    "enwik8": "http://mattmahoney.net/dc/enwik8.zip",
}
OUT = Path(__file__).parent / "data" / "input.txt"


def download(url):
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=300) as resp:
        raw = resp.read()
    if url.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            raw = z.read(z.namelist()[0])
    return raw.decode("utf-8", errors="replace")  # enwik8 is cut at 100 MB, mid-character


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="shakespeare")
    parser.add_argument("--file", help="use your own .txt file instead")
    args = parser.parse_args()

    text = Path(args.file).read_text(encoding="utf-8") if args.file else download(DATASETS[args.dataset])
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"saved {len(text):,} characters ({len(set(text)):,} different ones) to {OUT}")


if __name__ == "__main__":
    main()

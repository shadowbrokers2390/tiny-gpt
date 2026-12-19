# tiny-gpt

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shadowbrokers2390/tiny-gpt/blob/main/colab.ipynb)

A GPT-style language model written from scratch in PyTorch, in sizes from under 1 million to 85 million parameters. It reads text one character at a time and learns to predict the next character. Train it on Shakespeare and it writes new, fake Shakespeare. Train it on any text file and it learns to imitate that instead.

It's the same kind of model as ChatGPT, just thousands of times smaller.

## How it works

1. **Tokenize.** Every character in the training text gets a number. `"To be"` becomes something like `[32, 53, 1, 40, 43]`.
2. **Embed.** Each number is turned into a vector of 128 values the model learns (more in the bigger sizes). A second learned vector marks each position, so the model knows the order.
3. **Attention.** In each layer, every character looks back at the characters before it and decides which ones matter for predicting what comes next. A mask stops it from looking ahead, so it can't cheat by reading the answer. This happens in 4 heads at once, each free to learn different patterns, and is stacked in 4 layers.
4. **Predict.** The last layer gives a score for every possible next character. Training compares those scores with the real next character (cross-entropy loss) and nudges all the weights to do better, thousands of times over.
5. **Generate.** To write text, the model picks a next character from its scores, adds it to the input, and repeats.

All of this is in [model.py](model.py), about 120 lines.

## Run it

Needs Python 3.10 or later. In PowerShell, from this folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python prepare.py
python train.py
python sample.py --prompt "ROMEO:"
```

- `pip install` downloads PyTorch, about 200 MB for the CPU version.
- `prepare.py` downloads Tiny Shakespeare, about 1 MB.
- `train.py` takes roughly 10–30 minutes on a laptop CPU and much less with an NVIDIA GPU. The validation loss should fall from about 4.2 to roughly 1.7–2.0.

The loss for every checkpoint is saved in `out/log.csv`, so you can plot the training curve.

## Model sizes

```powershell
python train.py --size large
```

| Size | Parameters* | Layers | Heads | Embedding | Context | Dataset | Where to train |
|---|---|---|---|---|---|---|---|
| `small` (default) | 0.8M | 4 | 4 | 128 | 128 chars | shakespeare | Laptop CPU, 10–30 min |
| `medium` | 4.8M | 6 | 8 | 256 | 256 chars | shakespeare | Laptop CPU in a few hours, or a GPU |
| `large` | 10.8M | 6 | 6 | 384 | 256 chars | shakespeare or enwik8 | GPU |
| `xl` | 25.4M | 8 | 8 | 512 | 256 chars | enwik8 | GPU |
| `xxl` | 85.5M | 12 | 12 | 768 | 512 chars | enwik8 | GPU, about an hour or more on a free T4 |

\*With the Shakespeare character set. enwik8 has a few thousand different characters, which adds a few million parameters to the embedding.

Bigger only helps with enough text. Tiny Shakespeare is about 1 MB, so past `large` the model starts memorizing it instead of learning. You can see this in `out/log.csv` when the training loss keeps falling but the validation loss starts rising. For `xl` and `xxl`, use enwik8, the first 100 MB of English Wikipedia:

```powershell
python prepare.py --dataset enwik8
```

Training slowly lowers the learning rate after a short warm-up, which keeps the bigger models stable. On an NVIDIA GPU it also trains in half precision, which is about 2–3 times faster and uses half the memory.

## Free GPU

Click **Open in Colab** at the top. In Colab:

1. **Runtime → Change runtime type → T4 GPU.**
2. Set the size and dataset in the settings cell.
3. **Runtime → Run all.**

It trains, plots the loss curve, writes a sample and downloads the model. Free sessions disconnect after a while, so for `xxl` you may need to lower `ITERS`. Kaggle notebooks are another free option, with about 30 GPU hours a week.

## Train it on your own text

Any plain `.txt` file works, as long as it's at least a few hundred KB:

```powershell
python prepare.py --file my_text.txt
python train.py
```

## Options

```powershell
python train.py --size medium --iters 8000 --dropout 0.1
python sample.py --prompt "JULIET:" --tokens 1000 --temperature 1.0
```

Bigger settings learn more but train slower. A lower temperature gives safer, more repetitive text; a higher one gives wilder text.

## Tests

```powershell
python tests/test_model.py
```

They check that the model's shapes are right, that its starting loss makes sense, and that it really can't see future characters.

## Credits

The design follows Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) and his "Let's build GPT" lecture. Tiny Shakespeare comes from his [char-rnn](https://github.com/karpathy/char-rnn) repository.

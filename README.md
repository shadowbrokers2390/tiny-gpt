# tiny-gpt

A GPT-style language model written from scratch in PyTorch, in four sizes from 0.8 million to 25 million parameters. It reads text one character at a time and learns to predict the next character. Train it on Shakespeare and it writes new, fake Shakespeare. Train it on any text file and it learns to imitate that instead.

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

| Size | Parameters | Layers | Heads | Embedding | Context | Where to train |
|---|---|---|---|---|---|---|
| `small` (default) | 0.8M | 4 | 4 | 128 | 128 chars | Laptop CPU, 10–30 min |
| `medium` | 4.8M | 6 | 8 | 256 | 256 chars | Laptop CPU, a few hours, or a GPU |
| `large` | 10.8M | 6 | 6 | 384 | 256 chars | NVIDIA GPU, about 15 min |
| `xl` | 25.4M | 8 | 8 | 512 | 256 chars | NVIDIA GPU, plus more data |

No NVIDIA GPU? Google Colab gives you one for free: upload this folder to a notebook and run the same commands there.

Bigger isn't automatically better. Tiny Shakespeare is only about 1 MB of text, so `large` is about the biggest that helps. Past that, the model starts memorizing the training text instead of learning from it. You can see this in `out/log.csv` when the training loss keeps falling but the validation loss starts rising. For `xl`, train on several MB of text.

Training slowly lowers the learning rate after a short warm-up, which keeps the bigger models stable.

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

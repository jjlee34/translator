# Mandarin ⇄ English translator

A learning project: build a neural machine translator for Mandarin → English
and English → Mandarin, from data preparation to a Transformer trained from
scratch, on a Mac.

## Roadmap

1. **Data and tokenizer**: download, clean and split a parallel corpus; train a subword tokenizer. *(done)*
2. **Transformer from scratch**: build it, overfit ~1,000 pairs to check the code, then train on the full set. *(done)*
3. Add beam search and measure BLEU and chrF.
4. Train both directions in one model using `<2en>` / `<2zh>` tags.
5. Fine-tune a pretrained model (OPUS-MT) and compare.

## Setup

Use Python 3.10 or newer. On macOS, `/usr/bin/python3` is 3.9, so name the version explicitly:

```bash
python3.12 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## Step 1: data and tokenizer

Run the three scripts in order. Together they take under a minute.

```bash
python prep/download.py
```

```bash
python prep/clean.py
```

```bash
python prep/train_tokenizer.py
```

| Script | Output | What it does |
|---|---|---|
| `prep/download.py` | `data/raw/` | Downloads the Tatoeba Mandarin–English corpus from OPUS (~50k sentence pairs). |
| `prep/clean.py` | `data/clean/{train,dev,test}.{zh,en}`, `stats.json` | Normalises the text, drops bad pairs and splits the data. |
| `prep/train_tokenizer.py` | `models/tokenizer/spm.model` | Trains a joint 8k-piece SentencePiece BPE tokenizer and reports how it performs on dev. |

`data/` and `models/` are git-ignored; rerun the scripts to regenerate them.

### What the cleaning handles

These problems were found in the raw Tatoeba data:

- **Mixed scripts.** About 45% of the Chinese is Traditional. Everything is converted to Simplified with OpenCC, otherwise the model has to learn two spellings of every word.
- **Inconsistent punctuation.** Some lines use `!?,` and others `！？，`. Chinese is normalised to the full-width forms.
- **Stray spaces and invisible characters** (zero-width spaces, soft hyphens) are removed.
- **Bad pairs.** Lines containing pinyin, Chinese lines that are mostly English, English lines containing Chinese, very long sentences and misaligned pairs (`好` paired with a full sentence) are dropped. Each drop reason is counted in `stats.json`.
- **Test-set leakage.** Tatoeba often has one sentence with several translations. Pairs sharing a sentence on either side are grouped, and each group goes into one split, so no dev or test sentence appears in training.

Result: 49,562 of 49,851 pairs kept, split into 46,562 train, 1,500 dev and 1,500 test.

### Tokenizer notes

- **One vocabulary for both languages**, so a single model can translate in both directions. Ids 0–5 are fixed: `pad`, `unk`, `bos`, `eos`, `<2en>`, `<2zh>`.
- **`byte_fallback`**: rare Chinese characters not in the vocabulary become UTF-8 byte pieces instead of `<unk>`. About 1.5% of Chinese dev tokens are bytes.
- **SentencePiece's own normalisation is off** (`identity`), because its default NFKC would turn `？` back into `?` and undo the cleaning. With it off, every dev sentence decodes back to exactly the original text.
- A Chinese dev sentence averages 8 tokens and an English one 10.

Try it:

```python
import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file="models/tokenizer/spm.model")
print(sp.encode("我就是不能说不。", out_type=str))  # ['▁我', '就是', '不能', '说不', '。']
```

## Step 2: the Transformer

| File | What it contains |
|---|---|
| `nmt/model.py` | The Transformer written out layer by layer (attention, encoder, decoder), plus greedy decoding. |
| `nmt/data.py` | Turns text into token ids, length-sorted batches and padded tensors. |
| `train.py` | Training loop: label smoothing, warm-up learning-rate schedule, early stopping, checkpoints. |
| `translate.py` | Translates with a saved checkpoint. |

### 1. Sanity check (about 1 minute)

```bash
python train.py --overfit 1000
```

This trains on only 1,000 pairs with no regularisation and checks that the model can memorise them. A correct implementation ends with `PASS`: about 98% of the pairs reproduced exactly after ~37 epochs. If it fails, there is a bug in the code, which is much easier to find now than after an hour of training.

### 2. Full training (Mandarin → English)

```bash
python train.py
```

Each epoch takes 30–40 seconds on an M1 Pro. Training stops by itself when dev loss hasn't improved for 5 epochs, and the best model is saved to `models/zh-en/best.pt`. Every 5 epochs it prints a few dev translations so you can watch them improve. The first epochs produce nonsense like `I'tttt.`, which is normal.

What the numbers mean:
- **loss**: average cross-entropy per target token; lower is better. Train loss includes label smoothing, so it stays above dev loss.
- **ppl** (perplexity): `exp(dev loss)`, roughly how many tokens the model is choosing between at each step.
- **acc**: how often the most likely next token is the correct one, given the correct previous tokens.

For the other direction, or one model for both:

```bash
python train.py --direction en-zh
```

```bash
python train.py --direction both
```

### 3. Translate

```bash
python translate.py "我就是不能说不。"
```

Run it with no sentence for interactive mode, and add `--model models/en-zh/best.pt` to use a different checkpoint.

### Model choices

- **Size**: 3 encoder and 3 decoder layers, d_model 256, 4 heads, about 7.6M parameters. Bigger models overfit 46k sentence pairs. Try `--layers`, `--d-model` and `--heads` to experiment.
- **Pre-LayerNorm** instead of the original paper's post-LayerNorm, because it trains more stably.
- **Tied embeddings**: source embeddings, target embeddings and the output layer share one matrix, which the joint vocabulary makes possible.
- **Greedy decoding** picks the most likely token at each step. Beam search, coming next, usually does better.

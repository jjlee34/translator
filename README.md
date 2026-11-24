# Mandarin ⇄ English translator

A learning project: build a neural machine translator for Mandarin → English
and English → Mandarin, from data preparation to a Transformer trained from
scratch, on a Mac.

## Roadmap

1. **Data and tokenizer**: download, clean and split a parallel corpus; train a subword tokenizer. *(done)*
2. Build a Transformer and overfit it on ~1,000 pairs to check the code is correct.
3. Train on the full set, add beam search and measure BLEU and chrF.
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

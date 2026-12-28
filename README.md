# Mandarin ⇄ English translator

A learning project: build a neural machine translator for Mandarin → English
and English → Mandarin, from data preparation to a Transformer trained from
scratch, on a Mac.

## Roadmap

1. **Data and tokenizer**: download, clean and split a parallel corpus; train a subword tokenizer. *(done)*
2. **Transformer from scratch**: build it, overfit ~1,000 pairs to check the code, then train on the full set. *(done)*
3. **Beam search and evaluation**: BLEU and chrF scores, greedy vs beam. *(done)*
4. **Both directions and bigger models**: one model for zh→en and en→zh, with size presets. *(done; ready to train)*
5. **More data and better metrics**: 12× more training data, the WMT22 benchmark and COMET. *(ready to train)*
6. Fine-tune a pretrained model (OPUS-MT) and compare.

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
| `prep/download.py` | `data/raw/tatoeba.{zh,en}` | Downloads the Tatoeba Mandarin–English corpus from OPUS (~50k sentence pairs). |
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
- **Greedy decoding** picks the most likely token at each step. Beam search (step 3) usually does better.

## Step 3: beam search and evaluation

**Beam search** (`beam_search` in `nmt/model.py`) keeps the 5 best partial translations at each step instead of only the single best, so one bad early word doesn't ruin the sentence. Two settings matter:
- **Length penalty**: every extra token lowers a translation's total log-probability, so raw scores favour short outputs. The final choice divides by length.
- **`--no-repeat-ngram 3`** forbids repeating any 3-token sequence, a crude fix for loops like "stopped stopped stopped". It's off by default; try it.

**Evaluation** translates every dev (or test) sentence and scores it with `sacrebleu`:

```bash
python evaluate.py --model models/zh-en/best.pt
```

- **BLEU** (0–100): overlap of 1- to 4-word sequences with the reference translation. Strict: a correct synonym scores nothing.
- **chrF** (0–100): overlap of character sequences. More forgiving, and better suited to Chinese.
- Every translation is saved to `eval-*.txt` next to the checkpoint so you can read the mistakes.

Experiment on **dev** (the default). Use `--split test` only for final numbers: if you keep tuning against the test set, its score no longer measures performance on unseen data.

Baseline, the small zh→en model on dev:

| Decoding | BLEU | chrF |
|---|---|---|
| Greedy | 21.2 | 40.3 |
| Beam 5 | 22.8 | 41.7 |

`translate.py` now uses beam search by default; `--beam 1` switches back to greedy.

## Step 4: both directions and bigger models

One model can translate both ways: `--direction both` trains on every pair twice, once as zh→en and once as en→zh. The `<2en>` / `<2zh>` tag on the source tells the model which language to produce. Both directions share what they learn, and the model sees twice as many examples.

`--size` picks the model size:

| Size | Layers | d_model | Heads | Parameters | Dropout | Peak LR |
|---|---|---|---|---|---|---|
| small (default) | 3 + 3 | 256 | 4 | 7.6M | 0.1 | 1e-3 |
| medium | 4 + 4 | 384 | 6 | 19.6M | 0.2 | 7e-4 |
| large | 6 + 6 | 512 | 8 | 48.2M | 0.3 | 5e-4 |

Bigger models get more dropout and a lower learning rate because they overfit small datasets faster and train less stably. Any single setting can still be overridden, for example `--layers 5`.

Train a medium two-way model (about 3–5 minutes per epoch on an M1 Pro, so roughly 1.5–2 hours in total):

```bash
python train.py --direction both --size medium
```

Then compare it with the small model, using the same dev set:

```bash
python evaluate.py --model models/both-medium/best.pt
```

```bash
python translate.py --model models/both-medium/best.pt "Where is the train station?"
```

The large model takes about 9.5 minutes per epoch, roughly 3–4 hours in total; run it overnight with `--size large`.

**Expect diminishing returns.** With only 46k sentence pairs, the large model is likely to overfit and may score no better than medium. That's a useful result in itself: past a certain size, more data helps more than more parameters.

## Step 5: more data and better metrics

Tatoeba alone tops out quickly, and a model trained only on its short sentences fails on real-world text. Scored on the WMT22 benchmark, the medium two-way model gets **1.9 BLEU** zh→en (26.4 on Tatoeba dev) and **5.1 BLEU** en→zh.

### 1. Get the data (about 600 MB of downloads, then a minute of processing)

```bash
python prep/download.py --corpus all-extra
```

```bash
python prep/download_benchmark.py
```

```bash
python prep/build_expanded.py
```

```bash
python prep/train_tokenizer.py --data-dir data/expanded --out-dir models/tokenizer-expanded --vocab-size 16000
```

| Corpus | Kind of text | Pairs kept |
|---|---|---|
| Tatoeba | Short everyday sentences | 46,562 |
| News-Commentary | Opinion pieces on world news: formal, long | 82,223 |
| TED2013 | TED talk transcripts: spoken but well-formed | 147,919 |
| OpenSubtitles (random sample) | Film and TV dialogue: conversational, noisy | 300,000 |
| **Total** | | **576,704** (12.4× Tatoeba) |

What `prep/build_expanded.py` does beyond the original cleaning:
- **Leak removal.** Any extra pair whose sentence also appears in Tatoeba dev/test or in WMT22 is dropped: 9,104 subtitle pairs and 596 TED pairs. Without this, the model would be tested on sentences it trained on.
- **Alignment checks for long sentences.** In clean Tatoeba pairs with 20+ Chinese characters, 99% have English 1.75–5.35× as long. News-Commentary has a tail of pairs where one side has an extra sentence, so long pairs outside 1.6–6× are dropped.
- **Subtitle clean-up.** Dialogue dashes, formatting tags like `{\an8}`, invisible text-direction marks and song lyrics are removed.
- **Same dev and test.** They are copied unchanged from Tatoeba, so old and new models are compared on the same sentences.

The new tokenizer has 16k pieces instead of 8k and goes in its own folder, so existing models keep working. On WMT22 Chinese it needs 15% fewer tokens per sentence, and the share of characters it has to break into raw bytes halves (5.3% → 2.8%).

### 2. Train (overnight)

```bash
caffeinate -i python train.py --direction both --size medium --data expanded --patience 2 --epochs 12
```

- Each epoch takes about **64 minutes** on an M1 Pro (6,786 batches), so plan on 8–12 hours. The model is saved to `models/both-medium-expanded/`; your Tatoeba-only models are untouched.
- `caffeinate -i` stops the Mac from sleeping while the command runs. Keep it plugged in with the lid open.
- `--patience 2`: with this much data each epoch is a big step, so stop after 2 epochs without improvement instead of 5.
- **If it gets interrupted**, run the same command again with `--resume` added. The full training state is saved to `last.pt` after every epoch, so at most one epoch is lost.

The large model would take roughly twice as long per epoch, which isn't practical on a laptop for this much data.

### 3. Compare old and new

```bash
python evaluate.py --model models/both-medium-expanded/best.pt --split wmt22 --comet
```

```bash
python evaluate.py --model models/both-medium-expanded/best.pt --comet
```

Every score is appended to `models/scores.jsonl`, so before-and-after numbers are kept in one place. WMT22 sentences are long, so translating them takes about 15 minutes; COMET adds about 20 seconds per 1,500 sentences.

### Metrics: what Google and WMT use

| Metric | How it works | Used by |
|---|---|---|
| **BLEU** | Counts word sequences shared with a reference translation. | Everyone, for historical comparison. Correlates poorly with human judgement at high quality. |
| **chrF** | The same with character sequences. | WMT, as a cheap secondary metric. |
| **COMET** (`--comet`) | A neural network that reads the source, the translation and the reference, trained to predict human quality ratings. | WMT's main automatic metrics are neural ones like this. |
| **MetricX** | Google's neural metric, the same idea as COMET, built on Google's mT5 model. | Google; a top performer in WMT metric evaluations. Over 1B parameters and no ready-made package, so this project uses COMET. |
| **BLEURT** | Google's earlier neural metric. | Google, before MetricX. |
| **Human evaluation (MQM)** | Trained translators mark every error by type and severity. | The final word at Google and WMT. |

COMET (`Unbabel/wmt22-comet-da`) gives roughly 0–100 here; very good systems score in the mid-80s. The medium Tatoeba model scores 76.8 (zh→en) and 78.1 (en→zh) on Tatoeba dev. The first `--comet` run downloads a 2.3 GB model, and scoring needs about 5 GB of memory, so evaluate.py unloads the translator before loading COMET.

### Why the evaluation got memory-safe batching

The first WMT22 run used fixed batches of 64 sentences × 5 beams with sentences up to 128 tokens. Attention memory grows with the square of the length, the Mac's GPU shares its 16 GB of RAM, and the run filled 35 GB of swap and stalled for hours. `evaluate.py` now caps sentences × beams × length per batch (`--max-batch-tokens`) and frees GPU memory after each batch, which keeps peak memory around 400 MB.

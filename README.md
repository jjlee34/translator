# Mandarin ⇄ English translator

A learning project: a neural machine translator for Mandarin ⇄ English, in PyTorch. It covers data cleaning, a subword tokenizer, a Transformer written layer by layer, beam search and evaluation.

## Progress

1. Data cleaning and tokenizer *(done)*
2. Transformer from scratch *(done)*
3. Beam search, BLEU and chrF *(done)*
4. Both directions in one model, plus size presets *(done)*
5. 12× more training data, WMT22 benchmark and COMET *(ready to train)*
6. Fine-tune a pretrained model (OPUS-MT) and compare *(next)*

## Quick start (Tatoeba, ~50k sentence pairs)

```bash
python prep/download.py && python prep/clean.py && python prep/train_tokenizer.py
```

```bash
python train.py --overfit 1000
```

```bash
python train.py --direction both --size medium
```

```bash
python evaluate.py --model models/both-medium/best.pt
```

```bash
python translate.py --model models/both-medium/best.pt "我就是不能说不。"
```

The overfit run is a one-minute sanity check: a correct model memorises 1,000 pairs and prints `PASS`. Medium training takes about 1.5–2 hours.

## Expanded data (~577k pairs)

Adds News-Commentary, TED2013 and a 300k sample of OpenSubtitles, with leak removal against dev, test, WMT21 and WMT22, and a 16k tokenizer.

```bash
python prep/download.py --corpus all-extra && python prep/download_benchmark.py && python prep/build_expanded.py
```

```bash
python prep/train_tokenizer.py --data-dir data/expanded --out-dir models/tokenizer-expanded --vocab-size 16000
```

```bash
caffeinate -i python train.py --direction both --size medium --data expanded --patience 2 --epochs 12
```

```bash
python evaluate.py --model models/both-medium-expanded/best.pt --split wmt22 --comet
```

Training runs overnight; `caffeinate -i` keeps the Mac awake. If it stops, rerun the same command with `--resume`.

**Dev and test sets:** with `--data expanded`, checkpoints are chosen and early stopping is decided on **WMT21** (an earlier year of the same benchmark, covering the same kinds of real-world text), and **WMT22** is the final test that's never used for choices. Tatoeba dev is still scored with `evaluate.py`, so new models stay comparable with old ones. `--dev tatoeba` restores the old behaviour.

## Files

| File | What it does |
|---|---|
| `prep/download.py` | Downloads parallel corpora from OPUS |
| `prep/clean.py` | Traditional → Simplified, full-width punctuation, drops bad pairs, leak-free train/dev/test split |
| `prep/build_expanded.py` | Merges the extra corpora, filters noisy and misaligned pairs, removes test-set overlap |
| `prep/download_benchmark.py` | Fetches the WMT21 (dev) and WMT22 (test) sets |
| `prep/train_tokenizer.py` | Joint SentencePiece BPE vocabulary with `<2en>` / `<2zh>` direction tags |
| `nmt/model.py` | The Transformer (attention, encoder, decoder), greedy decoding and beam search |
| `nmt/data.py` | Token ids, length-sorted batches, padding |
| `train.py` | Training loop: label smoothing, warm-up, early stopping, checkpoints, `--resume` |
| `evaluate.py` | BLEU, chrF and COMET on Tatoeba dev or test, WMT21 or WMT22; results appended to `models/scores.jsonl` |
| `translate.py` | Translates a sentence in either direction |

Model sizes (`--size`): **small** 7.6M parameters, **medium** 19.6M, **large** 48.2M.

## Results so far

| Model | Tatoeba dev BLEU (zh→en / en→zh) | COMET dev | WMT22 BLEU |
|---|---|---|---|
| small, zh→en, beam 5 | 22.8 / – | – | – |
| medium, both, beam 5 | 26.4 / 29.9 | 76.8 / 78.1 | 1.9 / 5.1 |
| medium, both, **expanded data**, beam 5 | 28.7 / 34.0 | 82.2 / 84.1 | **8.9 / 20.7** |

Trained only on Tatoeba, the model handled short everyday sentences but failed on real-world text (WMT22). With 12× more data, its WMT22 BLEU rose 4–5× and it got better on Tatoeba too. WMT22 COMET for the expanded model is 60.8 (zh→en) and 63.6 (en→zh).

**Metrics:** BLEU counts shared word sequences; chrF counts shared character sequences. COMET is a neural metric trained on human ratings, similar to Google's MetricX. Chinese BLEU is counted on characters, so en→zh and zh→en scores aren't directly comparable.

## Lessons learned

- **Check for test leakage.** Tatoeba repeats sentences with different translations, so pairs are grouped before splitting.
- **SentencePiece's default normalisation undoes cleaning** (it turns `？` into `?`); it's set to `identity`.
- **Overfit a small set first.** It catches bugs in a minute instead of after hours of training.
- **More data beats more parameters** once a small dataset runs out.
- **Apple GPU memory:** PyTorch's MPS cache grows with every new batch shape, so `train.py` clears it every 50 batches. `evaluate.py` caps batch size by tokens so beam search on long sentences doesn't exhaust the shared RAM.
- **Experiment on dev.** Use `--split test` only for final numbers.

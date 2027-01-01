"""Score a checkpoint with BLEU, chrF and optionally COMET, comparing greedy decoding and beam search.

    python evaluate.py --model models/zh-en/best.pt
    python evaluate.py --model models/both-medium/best.pt --split wmt22 --comet

Splits:
  dev    Tatoeba dev (the default). Use it while experimenting, e.g. to pick a
         beam size or compare model sizes.
  test   Tatoeba test. Only for final numbers: if you keep tuning against
         test, its score stops meaning "unseen data".
  wmt21  The WMT21 benchmark: the dev set for models trained with
         --data expanded (train.py --dev wmt21). Same kinds of text as WMT22.
  wmt22  The WMT22 benchmark (prep/download_benchmark.py): independent,
         professionally translated, and much harder than Tatoeba. This is the
         kind of test set research papers and companies report on.

Metrics (0-100, higher is better):
  BLEU   How many 1- to 4-word sequences of the output also appear in the
         reference, with a penalty for being too short. Strict: a correct
         synonym scores nothing.
  chrF   The same idea with character sequences. More forgiving of word
         choice and word boundaries, which suits Chinese.
  COMET  (--comet) A neural network (XLM-RoBERTa, trained on human quality
         ratings) reads the source, the output and the reference and predicts
         how a human would rate the translation. It understands paraphrases,
         so it agrees with human judgement much better than BLEU or chrF.
         This is the kind of metric Google and WMT use today. The first run
         downloads its model (about 2.3 GB) from Hugging Face.
For Chinese output BLEU needs sacrebleu's "zh" tokenizer, which splits text
into characters; otherwise a whole sentence counts as one "word".

Every translation is written to <model dir>/eval-<split>-<direction>-<method>.txt
so you can read where the model goes wrong, and every score is appended to
models/scores.jsonl so you can compare runs later.
"""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

try:
    import sacrebleu
    import sentencepiece as spm
    import torch
except ModuleNotFoundError as e:
    # Usually means the project's virtual environment isn't active, so
    # `python` is another install (e.g. Anaconda) without these packages.
    raise SystemExit(f"{e}.\nThis project's packages are installed in .venv. Activate it first:\n  source .venv/bin/activate")

from nmt.data import DIRECTIONS, Example, collate, encode_source
from nmt.model import Transformer, beam_search, greedy_decode
from prep.clean import normalize_en, normalize_zh
from train import pick_device

COMET_MODEL = "Unbabel/wmt22-comet-da"


def load_eval_set(sp, split: str, data_dir: Path, benchmark_dir: Path, src_lang: str, tgt_lang: str, max_src_len: int) -> list[Example]:
    if split.startswith("wmt"):
        src_path = benchmark_dir / f"{split}.{src_lang}-{tgt_lang}.{src_lang}"
        ref_path = benchmark_dir / f"{split}.{src_lang}-{tgt_lang}.{tgt_lang}"
        if not src_path.exists():
            raise SystemExit(f"{src_path} not found. Run: python prep/download_benchmark.py")
        sources = src_path.read_text(encoding="utf-8").splitlines()
        refs = ref_path.read_text(encoding="utf-8").splitlines()
        # Give the model input that looks like its training data. The
        # references stay exactly as published.
        normalize = normalize_zh if src_lang == "zh" else normalize_en
        inputs = [normalize(s) for s in sources]
    else:
        sources = (data_dir / f"{split}.{src_lang}").read_text(encoding="utf-8").splitlines()
        refs = (data_dir / f"{split}.{tgt_lang}").read_text(encoding="utf-8").splitlines()
        inputs = sources  # already normalised by prep/clean.py

    examples = []
    for src_text, model_input, ref in zip(sources, inputs, refs):
        ids = encode_source(sp, model_input, tgt_lang)
        # A few benchmark sentences exceed the model's position table; keep
        # the start (and the end-of-sentence token) rather than crash.
        if len(ids) > max_src_len:
            ids = ids[: max_src_len - 1] + ids[-1:]
        examples.append(Example(ids, [], src_text, ref))
    return examples


def translate_all(model, sp, examples, device, method, args) -> list[str]:
    # A batch keeps decoding until its longest sentence is done, so batch
    # sentences of similar length together, then restore the original order.
    order = sorted(range(len(examples)), key=lambda i: len(examples[i].src))
    outputs: list[str] = [""] * len(examples)
    beams = 1 if method == "greedy" else args.beam
    # Memory grows with (sentences x beams x length), and attention with the
    # square of the length, so long sentences get smaller batches. On a Mac
    # the GPU shares RAM with everything else: overshooting means swapping.
    batches, current = [], []
    for i in order:
        longest = len(examples[i].src)  # sorted, so the newest is the longest
        if current and (len(current) + 1) * beams * longest > args.max_batch_tokens or len(current) == args.batch_size:
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)

    for indices in batches:
        src, _ = collate([Example(examples[i].src, [0], "", "") for i in indices], list(range(len(indices))))
        src = src.to(device)
        if method == "greedy":
            ids = greedy_decode(model, src)
        else:
            ids = beam_search(model, src, beam_size=args.beam, length_penalty=args.length_penalty, no_repeat_ngram=args.no_repeat_ngram)
        for i, x in zip(indices, ids):
            outputs[i] = sp.decode(x)
        if device.type == "mps":
            torch.mps.empty_cache()  # hand cached GPU memory back to the system
    return outputs


def load_comet():
    from comet import download_model, load_from_checkpoint

    print(f"Loading COMET ({COMET_MODEL})...")
    return load_from_checkpoint(download_model(COMET_MODEL))


def comet_score(comet, examples: list[Example], hyps: list[str]) -> float:
    data = [{"src": ex.src_text, "mt": hyp, "ref": ex.tgt_text} for ex, hyp in zip(examples, hyps)]
    accelerator = "mps" if torch.backends.mps.is_available() else "auto"
    # One data-loader worker (COMET requires at least one): on macOS each
    # worker is a whole new Python process, and the default of 2 wastes memory.
    out = comet.predict(data, batch_size=16, accelerator=accelerator, progress_bar=False, num_workers=1)
    return 100 * out.system_score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=Path("models/zh-en/best.pt"))
    parser.add_argument("--split", choices=["dev", "test", "wmt21", "wmt22"], default="dev")
    parser.add_argument("--data-dir", type=Path, default=Path("data/clean"))
    parser.add_argument("--benchmark-dir", type=Path, default=Path("data/benchmark"))
    parser.add_argument("--comet", action="store_true", help="also compute COMET (slower; downloads a 2.3 GB model once)")
    parser.add_argument("--beam", type=int, default=5, help="beam size")
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--no-repeat-ngram", type=int, default=0, help="e.g. 3 to forbid repeated 3-grams")
    parser.add_argument("--skip-greedy", action="store_true", help="only run beam search")
    parser.add_argument("--batch-size", type=int, default=64, help="most sentences per batch")
    parser.add_argument("--max-batch-tokens", type=int, default=6000, help="cap on sentences x beams x source length per batch")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = pick_device(args.device)
    checkpoint = torch.load(args.model, map_location="cpu")
    model = Transformer(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    sp = spm.SentencePieceProcessor(model_file=checkpoint["tokenizer"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model}: {checkpoint['direction']}, {n_params / 1e6:.1f}M parameters, epoch {checkpoint['epoch']} | split: {args.split}")

    methods = (["greedy"] if not args.skip_greedy else []) + ["beam"]
    runs = []  # (direction, label, examples, translations, scores)
    for src_lang, tgt_lang in DIRECTIONS[checkpoint["direction"]]:
        direction = f"{src_lang}-{tgt_lang}"
        examples = load_eval_set(sp, args.split, args.data_dir, args.benchmark_dir, src_lang, tgt_lang, model.config["max_len"] // 2)
        refs = [ex.tgt_text for ex in examples]
        for method in methods:
            start = time.time()
            hyps = translate_all(model, sp, examples, device, method, args)
            elapsed = time.time() - start
            scores = {
                "BLEU": sacrebleu.corpus_bleu(hyps, [refs], tokenize="zh" if tgt_lang == "zh" else "13a").score,
                "chrF": sacrebleu.corpus_chrf(hyps, [refs]).score,
            }
            label = "greedy" if method == "greedy" else f"beam {args.beam}"
            print(f"  {direction}  {label:<8}  BLEU {scores['BLEU']:5.1f}  chrF {scores['chrF']:5.1f}  ({len(examples):,} sentences, {elapsed:.0f}s)")
            out = args.model.parent / f"eval-{args.split}-{direction}-{method}.txt"
            with open(out, "w", encoding="utf-8") as f:
                for ex, hyp in zip(examples, hyps):
                    f.write(f"src: {ex.src_text}\nref: {ex.tgt_text}\nout: {hyp}\n\n")
            runs.append((direction, label, examples, hyps, scores))

    if args.comet:
        # Free the translator before loading COMET's 560M-parameter model.
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
        comet = load_comet()
        for direction, label, examples, hyps, scores in runs:
            start = time.time()
            scores["COMET"] = comet_score(comet, examples, hyps)
            print(f"  {direction}  {label:<8}  COMET {scores['COMET']:5.1f}  ({time.time() - start:.0f}s)")

    for direction, label, examples, hyps, scores in runs:
        record = {"time": datetime.now().isoformat(timespec="seconds"), "model": str(args.model), "epoch": checkpoint["epoch"],
                  "params_m": round(n_params / 1e6, 1), "split": args.split, "direction": direction, "method": label,
                  **{k: round(v, 2) for k, v in scores.items()}}
        with open(Path("models") / "scores.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    print(f"Translations written to {args.model.parent}/eval-{args.split}-*.txt; scores appended to models/scores.jsonl")


if __name__ == "__main__":
    main()

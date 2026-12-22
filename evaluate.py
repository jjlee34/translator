"""Score a checkpoint with BLEU and chrF, comparing greedy decoding and beam search.

    python evaluate.py --model models/zh-en/best.pt
    python evaluate.py --model models/both-medium/best.pt --split test

Use the dev split (the default) while experimenting, e.g. to pick a beam size
or compare model sizes. Run on test only for final numbers: if you keep
tuning against test, your test score stops meaning "unseen data".

Metrics (both 0-100, higher is better; computed with sacrebleu so numbers are
comparable with published results):
  BLEU  How many 1- to 4-word sequences of the output also appear in the
        reference, with a penalty for being too short. Strict: a correct
        synonym scores nothing.
  chrF  The same idea with character sequences. More forgiving of word
        choice and word boundaries, which suits Chinese.
For Chinese output BLEU needs sacrebleu's "zh" tokenizer, which splits text
into characters; otherwise a whole sentence counts as one "word".

Every translation is written to <model dir>/eval-<split>-<direction>-<method>.txt
so you can read where the model goes wrong.
"""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import time
from pathlib import Path

import sacrebleu
import sentencepiece as spm
import torch

from nmt.data import DIRECTIONS, collate, load_examples
from nmt.model import Transformer, beam_search, greedy_decode
from train import pick_device


def translate_all(model, sp, examples, device, method, args) -> list[str]:
    # A batch keeps decoding until its longest sentence is done, so batch
    # sentences of similar length together, then restore the original order.
    order = sorted(range(len(examples)), key=lambda i: len(examples[i].src))
    outputs: list[str] = [""] * len(examples)
    for start in range(0, len(order), args.batch_size):
        indices = order[start : start + args.batch_size]
        src, _ = collate(examples, indices)
        src = src.to(device)
        if method == "greedy":
            ids = greedy_decode(model, src)
        else:
            ids = beam_search(model, src, beam_size=args.beam, length_penalty=args.length_penalty, no_repeat_ngram=args.no_repeat_ngram)
        for i, x in zip(indices, ids):
            outputs[i] = sp.decode(x)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=Path("models/zh-en/best.pt"))
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--data-dir", type=Path, default=Path("data/clean"))
    parser.add_argument("--beam", type=int, default=5, help="beam size")
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--no-repeat-ngram", type=int, default=0, help="e.g. 3 to forbid repeated 3-grams")
    parser.add_argument("--skip-greedy", action="store_true", help="only run beam search")
    parser.add_argument("--batch-size", type=int, default=64)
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
    for src_lang, tgt_lang in DIRECTIONS[checkpoint["direction"]]:
        direction = f"{src_lang}-{tgt_lang}"
        # No length filter for evaluation: every sentence counts.
        examples = load_examples(sp, args.data_dir, args.split, direction, max_len=10_000)
        refs = [ex.tgt_text for ex in examples]
        for method in methods:
            start = time.time()
            hyps = translate_all(model, sp, examples, device, method, args)
            elapsed = time.time() - start
            bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize="zh" if tgt_lang == "zh" else "13a")
            chrf = sacrebleu.corpus_chrf(hyps, [refs])
            label = "greedy" if method == "greedy" else f"beam {args.beam}"
            print(f"  {direction}  {label:<8}  BLEU {bleu.score:5.1f}  chrF {chrf.score:5.1f}  ({len(examples):,} sentences, {elapsed:.0f}s)")

            out = args.model.parent / f"eval-{args.split}-{direction}-{method}.txt"
            with open(out, "w", encoding="utf-8") as f:
                for ex, hyp in zip(examples, hyps):
                    f.write(f"src: {ex.src_text}\nref: {ex.tgt_text}\nout: {hyp}\n\n")
    print(f"Translations written to {args.model.parent}/eval-{args.split}-*.txt")


if __name__ == "__main__":
    main()

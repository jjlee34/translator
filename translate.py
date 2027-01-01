"""Translate with a trained checkpoint.

    python translate.py --model models/both-medium-expanded/best.pt "I just couldn't say no."
    python translate.py --model models/both-medium-expanded/best.pt "我就是不能说不。"
    python translate.py "我就是不能说不。"   # default: the first small zh->en model

A "both" model translates either way; the direction comes from the input.
    python translate.py            # interactive: type sentences, Ctrl-D to quit
    python translate.py --beam 1 "我喜欢喝茶。"   # greedy decoding, for comparison

The input language is detected (Chinese characters -> Mandarin), and the
text gets the same normalisation as the training data.
"""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import re
import sys
from pathlib import Path

try:
    import sentencepiece as spm
    import torch
except ModuleNotFoundError as e:
    # Usually means the project's virtual environment isn't active, so
    # `python` is another install (e.g. Anaconda) without these packages.
    raise SystemExit(f"{e}.\nThis project's packages are installed in .venv. Activate it first:\n  source .venv/bin/activate")

from nmt.data import DIRECTIONS, encode_source
from nmt.model import Transformer, beam_search, greedy_decode
from prep.clean import CJK_RE, normalize_en, normalize_zh
from train import pick_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text", nargs="*", help="sentence to translate (omit for interactive mode)")
    parser.add_argument("--model", type=Path, default=Path("models/zh-en/best.pt"))
    parser.add_argument("--beam", type=int, default=5, help="beam size; 1 = greedy decoding")
    parser.add_argument("--no-repeat-ngram", type=int, default=0, help="e.g. 3 to forbid repeated 3-grams")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if not args.model.exists():
        sys.exit(f"{args.model} not found. Train one first: python train.py")
    device = pick_device(args.device)
    checkpoint = torch.load(args.model, map_location="cpu")
    model = Transformer(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    sp = spm.SentencePieceProcessor(model_file=checkpoint["tokenizer"])
    supported = {src for src, _ in DIRECTIONS[checkpoint["direction"]]}

    def translate(text: str) -> str:
        src_lang = "zh" if CJK_RE.search(text) else "en"
        if src_lang not in supported:
            return f"[this model translates {checkpoint['direction']}; input looks like {src_lang}]"
        text = normalize_zh(text) if src_lang == "zh" else normalize_en(text)
        tgt_lang = "en" if src_lang == "zh" else "zh"
        src = torch.tensor([encode_source(sp, text, tgt_lang)], device=device)
        if args.beam <= 1:
            ids = greedy_decode(model, src)[0]
        else:
            ids = beam_search(model, src, beam_size=args.beam, no_repeat_ngram=args.no_repeat_ngram)[0]
        return sp.decode(ids)

    if args.text:
        print(translate(" ".join(args.text)))
        return
    print(f"Loaded {args.model} ({checkpoint['direction']}, epoch {checkpoint['epoch']}). Type a sentence; Ctrl-D to quit.")
    for line in sys.stdin:
        if line.strip():
            print("->", translate(line.strip()))


if __name__ == "__main__":
    main()

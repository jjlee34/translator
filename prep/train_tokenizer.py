"""Train a joint SentencePiece tokenizer on the cleaned training data.

Why subwords? A model needs a fixed vocabulary. Whole words don't work for
Chinese (no spaces to split on) and give huge vocabularies for English;
single characters make sequences long. SentencePiece learns a vocabulary of
frequent pieces, e.g. "▁transl" + "ation", or "我们" as one piece, from raw
text with no language-specific rules. "▁" marks where a space was.

Why one *joint* vocabulary for both languages? It lets a single model
translate in both directions (selected with the <2en> / <2zh> tags), and
shared pieces (numbers, names like "Tom") get one embedding.

Only the training split is used, so dev/test stay unseen.

Output: models/tokenizer/spm.model (used by the model) and spm.vocab
(human-readable list of pieces with scores).

Usage:  python prep/train_tokenizer.py [--vocab-size 8000]

For the expanded data set (step 5), use a bigger vocabulary and a separate
folder, so models trained on the old tokenizer keep working:

    python prep/train_tokenizer.py --data-dir data/expanded --out-dir models/tokenizer-expanded --vocab-size 16000
"""

import argparse
import tempfile
from pathlib import Path

import sentencepiece as spm

# Target-language tags for a bidirectional model; reserved now so the
# tokenizer never splits them into pieces.
LANG_TAGS = ["<2en>", "<2zh>"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/clean"))
    parser.add_argument("--out-dir", type=Path, default=Path("models/tokenizer"))
    # ~8k suits a corpus this small; with millions of pairs use 16k-32k.
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--model-type", choices=["bpe", "unigram"], default="bpe")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.out_dir / "spm"

    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as tmp:
        for lang in ("zh", "en"):
            tmp.write((args.data_dir / f"train.{lang}").read_text(encoding="utf-8"))
        corpus = tmp.name

    spm.SentencePieceTrainer.train(
        input=corpus,
        model_prefix=str(prefix),
        vocab_size=args.vocab_size,
        model_type=args.model_type,
        # Chinese has thousands of characters; keep 99.95% of them as pieces.
        character_coverage=0.9995,
        # Characters outside the vocabulary become UTF-8 byte pieces instead
        # of <unk>, so no input is ever lost.
        byte_fallback=True,
        # clean.py already normalised the text. SentencePiece's default NFKC
        # would turn full-width "？" back into "?", so leave text unchanged.
        normalization_rule_name="identity",
        # Fixed ids the model code will rely on.
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        user_defined_symbols=LANG_TAGS,
        # Keep digits as separate pieces so numbers generalise.
        split_digits=True,
        # Learn from a random 2M-line sample; enough for a stable vocabulary
        # and much faster than reading every line of a large corpus.
        input_sentence_size=2_000_000,
        shuffle_input_sentence=True,
        minloglevel=2,
    )
    Path(corpus).unlink()

    report(prefix.with_suffix(".model"), args.data_dir)


def report(model_path: Path, data_dir: Path) -> None:
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    print(f"Saved {model_path} (vocab size {sp.get_piece_size():,})")
    print(f"special ids: pad={sp.pad_id()} unk={sp.unk_id()} bos={sp.bos_id()} eos={sp.eos_id()} "
          + " ".join(f"{t}={sp.piece_to_id(t)}" for t in LANG_TAGS))

    # Measure on dev, which the tokenizer has not seen.
    for lang in ("zh", "en"):
        lines = (data_dir / f"dev.{lang}").read_text(encoding="utf-8").splitlines()
        ids = sp.encode(lines)
        lengths = sorted(len(x) for x in ids)
        n_tokens = sum(lengths)
        n_bytes = sum(1 for seq in ids for i in seq if sp.is_byte(i))
        roundtrip = sum(sp.decode(x) == line for x, line in zip(ids, lines))
        print(f"dev.{lang}: avg {n_tokens / len(lines):.1f} tokens/sentence, "
              f"p99 {lengths[int(len(lengths) * 0.99)]}, max {lengths[-1]}, "
              f"byte-fallback tokens {n_bytes / n_tokens:.2%}, "
              f"lossless round-trip {roundtrip / len(lines):.1%}")

    print("\nExamples from dev:")
    for lang in ("zh", "en"):
        for line in (data_dir / f"dev.{lang}").read_text(encoding="utf-8").splitlines()[:3]:
            print(f"  {line}\n    -> {' '.join(sp.encode(line, out_type=str))}")


if __name__ == "__main__":
    main()

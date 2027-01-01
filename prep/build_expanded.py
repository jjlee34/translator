"""Build a bigger training set: Tatoeba's training pairs plus extra corpora.

    python prep/build_expanded.py
    python prep/build_expanded.py --opensubtitles-pairs 100000   # smaller, faster to train

Run prep/clean.py, prep/download.py --corpus all-extra and
prep/download_benchmark.py first.

What changes compared with prep/clean.py:

- Dev and test stay exactly the Tatoeba ones from data/clean, so scores
  before and after expanding the data are directly comparable.
- Leak removal. Any extra pair whose Chinese or English sentence also
  appears in Tatoeba dev/test or in the WMT21/WMT22 benchmarks is dropped.
  Subtitles in particular contain many short everyday sentences such as
  "你好吗？", and training on a test sentence inflates the score.
- Stricter filters for noisier data. Subtitles are aligned automatically
  by timing, so some "pairs" don't match; a tighter length-ratio range
  catches many of those. Subtitle markup (dialogue dashes, {\\an8} tags,
  music notes) is removed.
- Sampling. OpenSubtitles has 22M pairs, far more than a laptop can train
  on, so a random sample is kept (300k by default).

The same normalisation as clean.py is applied (Simplified Chinese, full-width
punctuation), so all corpora look alike to the model.

Output: data/expanded/train.{zh,en}, dev/test copied from data/clean, and
stats.json with per-corpus counts.
"""

import argparse
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path

from clean import normalize_en, normalize_zh, reject_reason

EXTRA_CORPORA = ["news-commentary", "ted2013", "opensubtitles"]
SUBTITLE_TAG_RE = re.compile(r"\{[^}]*\}|<[^>]*>")  # {\an8}, <i>...</i>
LEADING_DASH_RE = re.compile(r"^\s*[-–—]\s*")


def en_key(text: str) -> str:
    """Case- and punctuation-insensitive form, for leak checks."""
    return re.sub(r"[^\w\s']", "", text.lower()).strip()


def zh_key(text: str) -> str:
    return re.sub(r"[^\w]", "", text)


def clean_subtitle(text: str) -> str:
    text = SUBTITLE_TAG_RE.sub("", text)
    # Two speakers in one line ("-Yes! -No!") become "Yes! No!".
    text = re.sub(r"(?<=\s)[-–—]\s*", "", text)
    return LEADING_DASH_RE.sub("", text).strip()


def count_lines(path: Path) -> int:
    with open(path, "rb") as f:
        return sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(1 << 20), b""))


def read_corpus(name: str, raw_dir: Path, target: int | None, rng: random.Random):
    """Yield raw (zh, en) pairs, sampling about 2x `target` lines up front so
    that enough remain after filtering."""
    zh_path, en_path = raw_dir / f"{name}.zh", raw_dir / f"{name}.en"
    keep_prob = 1.0
    if target:
        total = count_lines(zh_path)
        keep_prob = min(1.0, 2 * target / total)
    with open(zh_path, encoding="utf-8") as fz, open(en_path, encoding="utf-8") as fe:
        for zh, en in zip(fz, fe):
            if keep_prob == 1.0 or rng.random() < keep_prob:
                yield zh.rstrip("\n"), en.rstrip("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--base-dir", type=Path, default=Path("data/clean"), help="cleaned Tatoeba splits")
    parser.add_argument("--benchmark-dir", type=Path, default=Path("data/benchmark"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/expanded"))
    parser.add_argument("--opensubtitles-pairs", type=int, default=300_000, help="how many subtitle pairs to keep")
    parser.add_argument("--max-zh-chars", type=int, default=150)
    parser.add_argument("--max-en-chars", type=int, default=400)
    # Tighter than Tatoeba's 0.3-12: noisy corpora have more misaligned pairs.
    parser.add_argument("--min-ratio", type=float, default=0.8)
    parser.add_argument("--max-ratio", type=float, default=8.0)
    parser.add_argument("--long-min-ratio", type=float, default=1.6, help="en/zh length bounds for pairs with 20+ Chinese characters")
    parser.add_argument("--long-max-ratio", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # Sentences that must never appear in training.
    protected_zh, protected_en = set(), set()
    for split in ("dev", "test"):
        protected_zh.update(map(zh_key, (args.base_dir / f"{split}.zh").read_text(encoding="utf-8").splitlines()))
        protected_en.update(map(en_key, (args.base_dir / f"{split}.en").read_text(encoding="utf-8").splitlines()))
    for path in sorted(args.benchmark_dir.glob("wmt2[12].*.*")):
        lines = path.read_text(encoding="utf-8").splitlines()
        if path.suffix == ".zh":
            protected_zh.update(zh_key(normalize_zh(x)) for x in lines)
        else:
            protected_en.update(en_key(normalize_en(x)) for x in lines)
    protected_zh.discard("")
    protected_en.discard("")
    print(f"protected sentences (dev, test, WMT21, WMT22): {len(protected_zh):,} zh, {len(protected_en):,} en")

    base_zh = (args.base_dir / "train.zh").read_text(encoding="utf-8").splitlines()
    base_en = (args.base_dir / "train.en").read_text(encoding="utf-8").splitlines()
    pairs = list(zip(base_zh, base_en))
    seen = set(pairs)
    stats = {"tatoeba": {"kept": len(pairs)}}

    for name in EXTRA_CORPORA:
        if not (args.raw_dir / f"{name}.zh").exists():
            raise SystemExit(f"{args.raw_dir}/{name}.zh not found. Run: python prep/download.py --corpus all-extra")
        target = args.opensubtitles_pairs if name == "opensubtitles" else None
        rejected, kept, n_read = Counter(), [], 0
        for raw_zh, raw_en in read_corpus(name, args.raw_dir, target, rng):
            n_read += 1
            zh, en = normalize_zh(raw_zh), normalize_en(raw_en)
            if name == "opensubtitles":
                # After normalising: the Chinese side uses a full-width dash
                # that only becomes "-" once NFKC has run.
                zh, en = clean_subtitle(zh), clean_subtitle(en)
            reason = reject_reason(zh, en, args)
            # For longer sentences the ratio is a reliable alignment check:
            # 99% of clean Tatoeba pairs with 20+ Chinese characters have
            # English 1.75-5.35x as long. News-Commentary has a tail of pairs
            # where one side has an extra sentence.
            if reason is None and len(zh) >= 20 and not (args.long_min_ratio <= len(en) / len(zh) <= args.long_max_ratio):
                reason = "long_pair_ratio"
            if reason is None and "♪" in zh + en:
                reason = "song_lyrics"
            if reason is None and (zh_key(zh) in protected_zh or en_key(en) in protected_en):
                reason = "in_dev_test_or_benchmark"
            if reason is None and (zh, en) in seen:
                reason = "duplicate"
            if reason:
                rejected[reason] += 1
                continue
            seen.add((zh, en))
            kept.append((zh, en))
        if target and len(kept) > target:
            rng.shuffle(kept)
            kept = kept[:target]
        pairs.extend(kept)
        stats[name] = {"read": n_read, "kept": len(kept), "rejected": dict(rejected.most_common())}
        print(f"{name}: read {n_read:,}, kept {len(kept):,}")
        for reason, n in rejected.most_common():
            print(f"    dropped {n:>8,} {reason}")
        for zh, en in rng.sample(kept, min(3, len(kept))):
            print(f"    e.g. {zh[:40]}  |  {en[:60]}")

    rng.shuffle(pairs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "train.zh", "w", encoding="utf-8") as fz, open(args.out_dir / "train.en", "w", encoding="utf-8") as fe:
        for zh, en in pairs:
            fz.write(zh + "\n")
            fe.write(en + "\n")
    for split in ("dev", "test"):
        for lang in ("zh", "en"):
            shutil.copy(args.base_dir / f"{split}.{lang}", args.out_dir / f"{split}.{lang}")
    stats["total_train_pairs"] = len(pairs)
    (args.out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\ntrain: {len(pairs):,} pairs ({len(pairs) / len(base_zh):.1f}x Tatoeba) -> {args.out_dir}/train.zh, .en")
    print(f"dev/test: copied unchanged from {args.base_dir}")


if __name__ == "__main__":
    main()

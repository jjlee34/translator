"""Clean the raw Tatoeba pairs and split them into train / dev / test.

What this does, in order:

1. Normalise text
   - Remove invisible characters (zero-width spaces, soft hyphens, ...).
   - Unicode NFKC, so look-alike characters collapse to one form.
   - Chinese: convert Traditional -> Simplified (about 45% of Tatoeba's
     Mandarin is Traditional; mixing scripts would make the model learn two
     spellings for every word), use full-width punctuation (，！？：；) and
     remove spaces between Chinese characters.
2. Filter out bad pairs
   - Empty lines, Chinese lines with no Chinese characters, Chinese lines
     with pinyin or that are mostly Latin letters, English lines containing Chinese.
   - Very long sentences, and pairs whose lengths don't match (a sign of a
     misaligned pair, e.g. "好" paired with a whole English sentence).
   - Exact duplicate pairs.
3. Split without leakage
   Tatoeba often has the same sentence with several translations. If
   "Let's try it." is in train and "Let's try it." is also in test, the
   test score is inflated. So pairs that share an English or a Chinese
   sentence are grouped and a whole group goes into exactly one split.

Output: data/clean/{train,dev,test}.{zh,en} and data/clean/stats.json

Usage:  python prep/clean.py
"""

import argparse
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from opencc import OpenCC

CJK = r"㐀-䶿一-鿿豈-﫿"
CJK_RE = re.compile(f"[{CJK}]")
LATIN_RE = re.compile(r"[A-Za-z]")
# Vowels with tone marks only appear in pinyin, never in English.
PINYIN_RE = re.compile("[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]")
INVISIBLE_RE = re.compile("[\u200b-\u200f\u00ad\u2060\ufeff\ufe00-\ufe0f\u202a-\u202e\u2066-\u2069]")  # zero-width, soft hyphen, variation selectors, text-direction marks
# A space with a Chinese character or full-width punctuation on either side.
ZH_SPACE_RE = re.compile(f"(?<=[{CJK}　-〿＀-￯“”‘’])\\s+|\\s+(?=[{CJK}　-〿＀-￯“”‘’])")
HALF_TO_FULL = str.maketrans({",": "，", "!": "！", "?": "？", ":": "：", ";": "；", "(": "（", ")": "）"})

t2s = OpenCC("t2s")


def normalize_common(text: str) -> str:
    text = INVISIBLE_RE.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.split())  # collapse all whitespace runs to one space


def normalize_en(text: str) -> str:
    return normalize_common(text)


def normalize_zh(text: str) -> str:
    text = normalize_common(text)
    text = t2s.convert(text)
    # NFKC turned full-width punctuation into ASCII; turn it back, because
    # standard Chinese text uses the full-width forms.
    text = text.translate(HALF_TO_FULL)
    # A trailing "." after Chinese should be the Chinese full stop.
    text = re.sub(f"(?<=[{CJK}])\\.$", "。", text)
    text = ZH_SPACE_RE.sub("", text)
    return text


def reject_reason(zh: str, en: str, args: argparse.Namespace) -> str | None:
    """Return why a pair should be dropped, or None to keep it."""
    if not zh or not en:
        return "empty"
    n_cjk = len(CJK_RE.findall(zh))
    if n_cjk == 0:
        return "zh_has_no_chinese"
    if PINYIN_RE.search(zh):
        return "zh_contains_pinyin"
    # Names like "Muiriel" are fine; a line that is mostly Latin letters is
    # usually untranslated English.
    if len(LATIN_RE.findall(zh)) > 3 * n_cjk:
        return "zh_mostly_latin"
    if CJK_RE.search(en):
        return "en_contains_chinese"
    if len(zh) > args.max_zh_chars or len(en) > args.max_en_chars:
        return "too_long"
    # English is typically 2-4x longer than Chinese in characters.
    ratio = len(en) / len(zh)
    if ratio < args.min_ratio or ratio > args.max_ratio:
        return "length_ratio"
    return None


def group_pairs(pairs: list[tuple[str, str]]) -> list[list[int]]:
    """Group pair indices so that pairs sharing a sentence (either side) end
    up in the same group. Uses union-find over sentences."""
    parent = list(range(len(pairs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_seen: dict[tuple[str, str], int] = {}
    for i, (zh, en) in enumerate(pairs):
        # Compare English case- and punctuation-insensitively, so
        # "Let's go!" and "let's go." count as the same sentence.
        en_key = re.sub(r"[^\w\s']", "", en.lower()).strip()
        for key in (("zh", zh), ("en", en_key)):
            if key in first_seen:
                parent[find(i)] = find(first_seen[key])
            else:
                first_seen[key] = i

    groups = defaultdict(list)
    for i in range(len(pairs)):
        groups[find(i)].append(i)
    return list(groups.values())


def write_split(out_dir: Path, name: str, pairs: list[tuple[str, str]]) -> None:
    with open(out_dir / f"{name}.zh", "w", encoding="utf-8") as fz, open(out_dir / f"{name}.en", "w", encoding="utf-8") as fe:
        for zh, en in pairs:
            fz.write(zh + "\n")
            fe.write(en + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zh", type=Path, default=Path("data/raw/tatoeba.zh"))
    parser.add_argument("--en", type=Path, default=Path("data/raw/tatoeba.en"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/clean"))
    parser.add_argument("--max-zh-chars", type=int, default=100)
    parser.add_argument("--max-en-chars", type=int, default=300)
    parser.add_argument("--min-ratio", type=float, default=0.3)
    parser.add_argument("--max-ratio", type=float, default=12.0)
    parser.add_argument("--dev-size", type=int, default=1500)
    parser.add_argument("--test-size", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    zh_lines = args.zh.read_text(encoding="utf-8").splitlines()
    en_lines = args.en.read_text(encoding="utf-8").splitlines()
    assert len(zh_lines) == len(en_lines), "the two files must have the same number of lines"

    rejected = Counter()
    examples: dict[str, tuple[str, str]] = {}
    seen = set()
    pairs = []
    for raw_zh, raw_en in zip(zh_lines, en_lines):
        zh, en = normalize_zh(raw_zh), normalize_en(raw_en)
        reason = reject_reason(zh, en, args)
        if reason is None and (zh, en) in seen:
            reason = "duplicate"
        if reason:
            rejected[reason] += 1
            examples.setdefault(reason, (raw_zh, raw_en))
            continue
        seen.add((zh, en))
        pairs.append((zh, en))

    # Shuffle groups (not pairs), then fill test, then dev, rest is train.
    groups = group_pairs(pairs)
    random.Random(args.seed).shuffle(groups)
    splits: dict[str, list[tuple[str, str]]] = {"test": [], "dev": [], "train": []}
    targets = {"test": args.test_size, "dev": args.dev_size}
    for group in groups:
        # Keep very large groups (common short sentences) in train.
        name = next((s for s in ("test", "dev") if len(splits[s]) < targets[s] and len(group) <= 5), "train")
        splits[name].extend(pairs[i] for i in group)
    rng = random.Random(args.seed)
    for split in splits.values():
        rng.shuffle(split)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, split_pairs in splits.items():
        write_split(args.out_dir, name, split_pairs)

    stats = {
        "raw_pairs": len(zh_lines),
        "kept_pairs": len(pairs),
        "rejected": dict(rejected.most_common()),
        "rejected_examples": examples,
        "splits": {name: len(p) for name, p in splits.items()},
        "largest_group": max(len(g) for g in groups),
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"raw pairs:  {len(zh_lines):,}")
    print(f"kept pairs: {len(pairs):,}")
    for reason, n in rejected.most_common():
        zh, en = examples[reason]
        print(f"  dropped {n:>5,} {reason:<20} e.g. {zh[:30]!r} / {en[:40]!r}")
    for name, split_pairs in splits.items():
        print(f"{name:<5} {len(split_pairs):>6,} pairs -> {args.out_dir}/{name}.zh, .en")


if __name__ == "__main__":
    main()

"""Download the WMT21 and WMT22 Chinese-English test sets.

WMT is the yearly machine-translation shared task where research and
industry systems are compared on the same professionally translated test
sets. WMT22's "general" test set mixes news, e-commerce, social media and
conversation, so it is much harder than Tatoeba's short sentences.

Each direction has its own set, whose sources were originally written in that
language (translating real Chinese text is a different task from translating
English that was itself translated into Chinese).

How they are used (the standard practice in MT research):
  WMT21  dev set: picks the best checkpoint and decides early stopping.
  WMT22  final test: never used for choices, so its score stays independent.

Output, one sentence per line:
  data/benchmark/wmt21.zh-en.zh / .en   Chinese sources, English references
  data/benchmark/wmt21.en-zh.en / .zh   English sources, Chinese references
  data/benchmark/wmt22.zh-en.zh / .en   1,875 Chinese sources, English references
  data/benchmark/wmt22.en-zh.en / .zh   2,037 English sources, Chinese references

Usage:  python prep/download_benchmark.py
"""

import os
from pathlib import Path

OUT_DIR = Path("data/benchmark")
# sacrebleu caches downloads here instead of ~/.sacrebleu.
os.environ.setdefault("SACREBLEU", str(OUT_DIR / "cache"))

from sacrebleu.utils import get_reference_files, get_source_file  # noqa: E402

TEST_SETS = ("wmt21", "wmt22")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for test_set in TEST_SETS:
        for src, tgt in (("zh", "en"), ("en", "zh")):
            download(test_set, src, tgt)


def download(test_set: str, src: str, tgt: str) -> None:
    pair = f"{src}-{tgt}"
    sources = Path(get_source_file(test_set, pair)).read_text(encoding="utf-8").splitlines()
    references = Path(get_reference_files(test_set, pair)[0]).read_text(encoding="utf-8").splitlines()
    assert len(sources) == len(references)
    (OUT_DIR / f"{test_set}.{pair}.{src}").write_text("\n".join(sources) + "\n", encoding="utf-8")
    (OUT_DIR / f"{test_set}.{pair}.{tgt}").write_text("\n".join(references) + "\n", encoding="utf-8")
    print(f"{test_set} {pair}: {len(sources):,} sentences -> {OUT_DIR}/{test_set}.{pair}.{{{src},{tgt}}}")


if __name__ == "__main__":
    main()

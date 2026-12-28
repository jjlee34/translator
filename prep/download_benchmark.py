"""Download the WMT22 Chinese-English test sets, an independent benchmark.

WMT is the yearly machine-translation shared task where research and
industry systems are compared on the same professionally translated test
sets. WMT22's "general" test set mixes news, e-commerce, social media and
conversation, so it is much harder than Tatoeba's short sentences.

Each direction has its own set, whose sources were originally written in that
language (translating real Chinese text is a different task from translating
English that was itself translated into Chinese).

Output, one sentence per line:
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

TEST_SET = "wmt22"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for src, tgt in (("zh", "en"), ("en", "zh")):
        pair = f"{src}-{tgt}"
        sources = Path(get_source_file(TEST_SET, pair)).read_text(encoding="utf-8").splitlines()
        references = Path(get_reference_files(TEST_SET, pair)[0]).read_text(encoding="utf-8").splitlines()
        assert len(sources) == len(references)
        (OUT_DIR / f"{TEST_SET}.{pair}.{src}").write_text("\n".join(sources) + "\n", encoding="utf-8")
        (OUT_DIR / f"{TEST_SET}.{pair}.{tgt}").write_text("\n".join(references) + "\n", encoding="utf-8")
        print(f"{TEST_SET} {pair}: {len(sources):,} sentences -> {OUT_DIR}/{TEST_SET}.{pair}.{{{src},{tgt}}}")


if __name__ == "__main__":
    main()

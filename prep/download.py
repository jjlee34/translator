"""Download Mandarin–English parallel corpora from OPUS (opus.nlpl.eu).

    python prep/download.py                        # Tatoeba only (step 1)
    python prep/download.py --corpus all-extra     # the extra corpora for the expanded set
    python prep/download.py --corpus ted2013

Corpora (pairs as listed by OPUS, before cleaning):
  tatoeba          ~50k   short, simple, crowd-translated sentences
  news-commentary  ~126k  opinion articles on world news: formal, long sentences
  ted2013          ~155k  TED talk transcripts: spoken but well-formed
  opensubtitles    ~22M   film and TV subtitles: conversational, noisy alignment
                          (a 567 MB download; prep/build_expanded.py samples from it)

Each corpus is saved as data/raw/<corpus>.zh and data/raw/<corpus>.en, one
sentence per line, where line N of each file is a pair.
"""

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

OPUS = "https://object.pouta.csc.fi"
# OPUS names Chinese differently per corpus: "cmn" (ISO 639-3 Mandarin) for
# Tatoeba, "zh_CN" for OpenSubtitles, plain "zh" for most others.
CORPORA = {
    "tatoeba": (f"{OPUS}/OPUS-Tatoeba/v2026-07-08/moses/cmn-en.txt.zip", "cmn"),
    "news-commentary": (f"{OPUS}/OPUS-News-Commentary/v16/moses/en-zh.txt.zip", "zh"),
    "ted2013": (f"{OPUS}/OPUS-TED2013/v1.1/moses/en-zh.txt.zip", "zh"),
    "opensubtitles": (f"{OPUS}/OPUS-OpenSubtitles/v2024/moses/en-zh_CN.txt.zip", "zh_CN"),
}
EXTRA = ["news-commentary", "ted2013", "opensubtitles"]


def download(name: str, out_dir: Path) -> None:
    url, zh_code = CORPORA[name]
    targets = {f".{zh_code}": out_dir / f"{name}.zh", ".en": out_dir / f"{name}.en"}
    if all(t.exists() for t in targets.values()):
        print(f"{name}: already downloaded")
        return

    print(f"{name}: downloading {url}")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "corpus.zip"
        # Stream to disk rather than memory: OpenSubtitles is over 500 MB.
        with urllib.request.urlopen(url) as resp, open(archive, "wb") as f:
            shutil.copyfileobj(resp, f, length=1 << 20)
        print(f"  {archive.stat().st_size / 1e6:.0f} MB")

        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                # Only the two sentence files (skip README, LICENSE, ids), and
                # never trust paths inside an archive.
                if "/" in member or ".." in member:
                    continue
                for suffix, target in targets.items():
                    if member.endswith(suffix):
                        with zf.open(member) as src, open(target, "wb") as dst:
                            shutil.copyfileobj(src, dst, length=1 << 20)
                        with open(target, "rb") as f:
                            n_lines = sum(1 for _ in f)
                        print(f"  wrote {target} ({n_lines:,} lines)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", choices=[*CORPORA, "all-extra"], default="tatoeba")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in EXTRA if args.corpus == "all-extra" else [args.corpus]:
        download(name, args.out_dir)


if __name__ == "__main__":
    main()

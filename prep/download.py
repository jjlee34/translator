"""Download the Tatoeba Mandarin–English parallel corpus from OPUS.

Tatoeba is a crowd-sourced collection of short, simple sentences with
translations. It is small (~50k zh–en pairs), which makes it a good first
dataset: everything trains quickly on a laptop.

Output: data/raw/Tatoeba.cmn-en.cmn and data/raw/Tatoeba.cmn-en.en,
two files with one sentence per line, where line N of each file is a pair.

Usage:  python prep/download.py
"""

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

# "cmn" is the ISO 639-3 code for Mandarin Chinese, which is what OPUS uses
# for Tatoeba. OPUS sorts the pair alphabetically, hence "cmn-en".
DEFAULT_URL = "https://object.pouta.csc.fi/OPUS-Tatoeba/v2026-07-08/moses/cmn-en.txt.zip"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.url}")
    with urllib.request.urlopen(args.url) as resp:
        payload = resp.read()
    print(f"  {len(payload) / 1e6:.1f} MB")

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for name in zf.namelist():
            # Only extract the two sentence files (skip README/LICENSE/ids),
            # and never trust paths inside an archive.
            if not name.endswith((".cmn", ".en")) or "/" in name or ".." in name:
                continue
            target = args.out_dir / name
            target.write_bytes(zf.read(name))
            n_lines = target.read_text(encoding="utf-8").count("\n")
            print(f"  wrote {target} ({n_lines:,} lines)")


if __name__ == "__main__":
    main()

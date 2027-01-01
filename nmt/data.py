"""Turn the cleaned text files into padded tensor batches.

Each example is a (source, target) pair of token-id lists:

    source: <2en> 我 就是 不能 说不 。 </s>        the tag says which language to produce
    target: <s> ▁I ▁just ▁couldn ' t ▁say ▁no . </s>

During training the decoder input is target[:-1] and the labels are
target[1:] ("teacher forcing": predict each next token given the true
previous ones).
"""

import random
from dataclasses import dataclass
from pathlib import Path

import sentencepiece as spm
import torch

# Fixed by prep/train_tokenizer.py.
PAD, UNK, BOS, EOS = 0, 1, 2, 3
LANG_TAG = {"en": "<2en>", "zh": "<2zh>"}
DIRECTIONS = {
    "zh-en": [("zh", "en")],
    "en-zh": [("en", "zh")],
    "both": [("zh", "en"), ("en", "zh")],
}


@dataclass
class Example:
    src: list[int]
    tgt: list[int]
    src_text: str
    tgt_text: str


def encode_source(sp: spm.SentencePieceProcessor, text: str, tgt_lang: str) -> list[int]:
    return [sp.piece_to_id(LANG_TAG[tgt_lang])] + sp.encode(text) + [EOS]


def load_examples(
    sp: spm.SentencePieceProcessor,
    data_dir: Path,
    split: str,
    direction: str,
    max_len: int,
    limit: int | None = None,
) -> list[Example]:
    texts = {lang: (data_dir / f"{split}.{lang}").read_text(encoding="utf-8").splitlines()[:limit] for lang in ("zh", "en")}
    pairs = {(s, t): list(zip(texts[s], texts[t])) for s, t in DIRECTIONS[direction]}
    return encode_pairs(sp, pairs, max_len)


def load_benchmark_examples(
    sp: spm.SentencePieceProcessor,
    benchmark_dir: Path,
    name: str,
    direction: str,
    max_len: int,
    normalize: dict,
) -> list[Example]:
    """Load a WMT test set (e.g. "wmt21") as examples.

    Unlike our own splits, WMT has a separate set per direction, each with
    sources originally written in that language. Both sides are normalised
    like the training data, because dev loss compares the model's predictions
    with the reference token by token.
    """
    pairs = {}
    for s, t in DIRECTIONS[direction]:
        read = lambda lang: (benchmark_dir / f"{name}.{s}-{t}.{lang}").read_text(encoding="utf-8").splitlines()
        pairs[(s, t)] = [(normalize[s](a), normalize[t](b)) for a, b in zip(read(s), read(t))]
    return encode_pairs(sp, pairs, max_len)


def encode_pairs(sp: spm.SentencePieceProcessor, pairs: dict, max_len: int) -> list[Example]:
    examples = []
    for (src_lang, tgt_lang), texts in pairs.items():
        for src_text, tgt_text in texts:
            src = encode_source(sp, src_text, tgt_lang)
            tgt = [BOS] + sp.encode(tgt_text) + [EOS]
            # Skip rather than truncate: a cut-off target teaches the model to
            # stop mid-sentence. With Tatoeba almost nothing is this long.
            if len(src) <= max_len and len(tgt) <= max_len:
                examples.append(Example(src, tgt, src_text, tgt_text))
    return examples


def make_batches(examples: list[Example], max_tokens: int, rng: random.Random | None = None) -> list[list[int]]:
    """Group example indices into batches of roughly `max_tokens` tokens.

    Sorting by length first means sentences of similar length share a batch,
    so little compute is wasted on padding. With `rng`, ties are broken
    randomly and batch order is shuffled, so each epoch differs.
    """
    order = list(range(len(examples)))
    if rng:
        rng.shuffle(order)
    order.sort(key=lambda i: (len(examples[i].src), len(examples[i].tgt)))  # stable sort keeps the shuffle within ties

    batches, current, longest = [], [], 0
    for i in order:
        n = max(len(examples[i].src), len(examples[i].tgt))
        if current and max(longest, n) * (len(current) + 1) > max_tokens:
            batches.append(current)
            current, longest = [], 0
        current.append(i)
        longest = max(longest, n)
    if current:
        batches.append(current)
    if rng:
        rng.shuffle(batches)
    return batches


def pad(seqs: list[list[int]]) -> torch.Tensor:
    out = torch.full((len(seqs), max(map(len, seqs))), PAD, dtype=torch.long)
    for row, seq in enumerate(seqs):
        out[row, : len(seq)] = torch.tensor(seq)
    return out


def collate(examples: list[Example], indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    return pad([examples[i].src for i in indices]), pad([examples[i].tgt for i in indices])

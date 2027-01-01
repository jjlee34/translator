"""Train the Transformer translator.

Sanity check first (milestone 2). A correct model should memorise a small
set almost perfectly; if it can't, there is a bug, not a data problem:

    python train.py --overfit 1000

Full training on all ~46k pairs, Mandarin -> English:

    python train.py

Other directions: --direction en-zh, or --direction both for one model that
translates both ways (selected by the <2en>/<2zh> tag on the source).

More data: --data expanded trains on ~577k pairs (prep/build_expanded.py)
instead of Tatoeba's 46k, with its own 16k tokenizer. Epochs take much
longer, so a smaller --patience is sensible:

    python train.py --direction both --size medium --data expanded --patience 3

Dev set (--dev): the set whose loss picks the best checkpoint and decides
early stopping. With --data expanded it defaults to WMT21, an earlier year of
the WMT benchmark: the same kinds of real-world text as the WMT22 test set,
but never used for scoring. Tatoeba dev is still the default for --data
tatoeba, and evaluate.py scores both. Run prep/download_benchmark.py first.

Model size: --size small (default, ~7.6M parameters), medium or large. Bigger
models can learn more but overfit small datasets faster, so they also get
more dropout and a lower learning rate. Compare sizes with evaluate.py.

    python train.py --direction both --size medium

The best checkpoint (lowest dev loss) is saved to <out-dir>/best.pt; use it
with translate.py.
"""

import os

# Use the CPU for any operation the Mac GPU (MPS) backend doesn't support yet.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import math
import random
import time
from pathlib import Path

try:
    import sentencepiece as spm
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as e:
    # Usually means the project's virtual environment isn't active, so
    # `python` is another install (e.g. Anaconda) without these packages.
    raise SystemExit(f"{e}.\nThis project's packages are installed in .venv. Activate it first:\n  source .venv/bin/activate")

from nmt.data import DIRECTIONS, PAD, Example, collate, load_benchmark_examples, load_examples, make_batches
from prep.clean import normalize_en, normalize_zh
from nmt.model import Transformer, greedy_decode

# Each training set goes with the tokenizer trained on it.
DATASETS = {
    "tatoeba": (Path("data/clean"), Path("models/tokenizer/spm.model")),
    "expanded": (Path("data/expanded"), Path("models/tokenizer-expanded/spm.model")),
}
BENCHMARK_DIR = Path("data/benchmark")

# Architecture and the regularisation / learning rate that suit it.
SIZES = {
    "small": dict(d_model=256, heads=4, layers=3, d_ff=1024, dropout=0.1, lr=1e-3),
    "medium": dict(d_model=384, heads=6, layers=4, d_ff=1536, dropout=0.2, lr=7e-4),
    "large": dict(d_model=512, heads=8, layers=6, d_ff=2048, dropout=0.3, lr=5e-4),
}


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def learning_rate(step: int, peak: float, warmup: int) -> float:
    """Linear warm-up to `peak`, then decay with 1/sqrt(step).

    Warm-up matters for Transformers: early on, Adam's statistics are poor
    and large steps can wreck the attention layers before they learn anything.
    """
    step = max(step, 1)
    return peak * min(step / warmup, math.sqrt(warmup / step))


def run_epoch(model, examples, batches, device, label_smoothing, optimizer=None, schedule=None, clip=1.0, empty_cache_every=50):
    """One pass over `batches`. Trains if an optimizer is given, otherwise just
    evaluates. Returns (loss per target token, next-token accuracy)."""
    training = optimizer is not None
    model.train(training)
    total_loss, total_correct, total_tokens = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for batch_no, indices in enumerate(batches, 1):
            src, tgt = (t.to(device) for t in collate(examples, indices))
            tgt_in, labels = tgt[:, :-1], tgt[:, 1:]  # teacher forcing: predict token t+1 from tokens <= t
            logits = model(src, tgt_in)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=PAD,
                label_smoothing=label_smoothing,
                reduction="sum",
            )
            n_tokens = (labels != PAD).sum().item()

            if training:
                for group in optimizer.param_groups:
                    group["lr"] = schedule()
                optimizer.zero_grad(set_to_none=True)
                (loss / n_tokens).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()

            total_loss += loss.item()
            total_correct += ((logits.argmax(-1) == labels) & (labels != PAD)).sum().item()
            total_tokens += n_tokens
            del logits, loss  # free this batch's tensors before the next forward pass
            # Every batch has a different shape, and on Apple GPUs PyTorch keeps a cached
            # memory block per shape without reusing it. Without this, the cache grows by
            # about 1 GB per 50 batches until training runs out of memory.
            if device.type == "mps" and batch_no % empty_cache_every == 0:
                torch.mps.empty_cache()
    return total_loss / total_tokens, total_correct / total_tokens


def translate_examples(model, sp, examples: list[Example], device, batch_size=64) -> list[str]:
    outputs = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        src, _ = collate(chunk, list(range(len(chunk))))
        outputs.extend(sp.decode(ids) for ids in greedy_decode(model, src.to(device)))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--direction", choices=DIRECTIONS, default="zh-en")
    parser.add_argument("--overfit", type=int, metavar="N", help="sanity check: train and evaluate on the first N training pairs only")
    parser.add_argument("--data", choices=DATASETS, default="tatoeba", help="training set; also picks the matching tokenizer")
    parser.add_argument("--data-dir", type=Path, help="override the --data folder")
    parser.add_argument("--tokenizer", type=Path, help="override the --data tokenizer")
    parser.add_argument("--dev", choices=["tatoeba", "wmt21"], help="dev set for checkpoint selection and early stopping (default: wmt21 with --data expanded, else tatoeba)")
    parser.add_argument("--out-dir", type=Path, help="default: models/<direction> (or models/overfit-<direction>)")
    # Model size: pick a preset, then optionally override single settings.
    parser.add_argument("--size", choices=SIZES, default="small", help="small ~7.6M, medium ~20M, large ~48M parameters")
    parser.add_argument("--d-model", type=int, help="width of every vector")
    parser.add_argument("--heads", type=int, help="attention heads (must divide d-model)")
    parser.add_argument("--layers", type=int, help="encoder layers, and the same number of decoder layers")
    parser.add_argument("--d-ff", type=int, help="hidden size of the feed-forward blocks")
    parser.add_argument("--dropout", type=float, help="default from --size (0 with --overfit)")
    # Training.
    parser.add_argument("--epochs", type=int, help="maximum epochs; default 50 (200 with --overfit)")
    parser.add_argument("--patience", type=int, default=5, help="stop after this many epochs without dev improvement")
    parser.add_argument("--max-tokens", type=int, default=4096, help="tokens per batch (lower it if you run out of memory)")
    parser.add_argument("--lr", type=float, help="peak learning rate (default from --size)")
    parser.add_argument("--warmup", type=int, help="warm-up steps; default 1000 (100 with --overfit)")
    parser.add_argument("--label-smoothing", type=float, help="default 0.1 (0 with --overfit)")
    parser.add_argument("--max-len", type=int, default=128, help="skip pairs longer than this many tokens")
    parser.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    parser.add_argument("--resume", action="store_true", help="continue from <out-dir>/last.pt after an interruption")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    # Memorising needs no regularisation, and a much shorter warm-up.
    overfit = args.overfit is not None
    for key, value in SIZES[args.size].items():
        if getattr(args, key) is None:
            setattr(args, key, 0.0 if (key == "dropout" and overfit) else value)
    args.label_smoothing = args.label_smoothing if args.label_smoothing is not None else (0.0 if overfit else 0.1)
    args.epochs = args.epochs or (200 if overfit else 50)
    args.warmup = args.warmup or (100 if overfit else 1000)
    args.data_dir = args.data_dir or DATASETS[args.data][0]
    args.tokenizer = args.tokenizer or DATASETS[args.data][1]
    args.dev = args.dev or ("wmt21" if args.data == "expanded" else "tatoeba")
    # e.g. models/both-medium, or models/both-medium-expanded for the bigger data set.
    name = args.direction if args.size == "small" else f"{args.direction}-{args.size}"
    if args.data != "tatoeba":
        name += f"-{args.data}"
    args.out_dir = args.out_dir or Path("models") / (f"overfit-{name}" if overfit else name)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device(args.device)
    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))

    train = load_examples(sp, args.data_dir, "train", args.direction, args.max_len, limit=args.overfit)
    # In overfit mode we measure memorisation, so "dev" is the training set itself.
    if overfit:
        dev = train
    elif args.dev == "tatoeba":
        dev = load_examples(sp, args.data_dir, "dev", args.direction, args.max_len)
    else:
        normalize = {"zh": normalize_zh, "en": normalize_en}
        dev = load_benchmark_examples(sp, BENCHMARK_DIR, args.dev, args.direction, args.max_len, normalize)
    dev_batches = make_batches(dev, args.max_tokens)
    samples = dev[:: max(1, len(dev) // 4)][:4]

    model = Transformer(
        vocab_size=sp.get_piece_size(),
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=args.layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        max_len=max(256, args.max_len * 2),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9)
    step = 0

    def schedule() -> float:
        nonlocal step
        step += 1
        return learning_rate(step, args.lr, args.warmup)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"device: {device} | direction: {args.direction} | train pairs: {len(train):,} | dev: {'train set' if overfit else args.dev}, {len(dev):,} pairs")
    print(f"model: {args.size}, {n_params / 1e6:.1f}M parameters | dropout {args.dropout} | peak lr {args.lr} | checkpoints -> {args.out_dir}/")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    best_dev, bad_epochs, history, first_epoch = float("inf"), 0, [], 1
    last_path = args.out_dir / "last.pt"
    if args.resume:
        if not last_path.exists():
            raise SystemExit(f"--resume: {last_path} not found")
        state = torch.load(last_path, map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, best_dev, bad_epochs, history = state["step"], state["best_dev"], state["bad_epochs"], state["history"]
        first_epoch = state["epoch"] + 1
        rng.setstate(state["rng"])
        print(f"resumed from {last_path}: continuing at epoch {first_epoch} (step {step}, best dev loss {best_dev:.3f})")
        if state.get("dev", "tatoeba") != args.dev:
            # Losses on different dev sets aren't comparable, so start the
            # best-checkpoint and early-stopping bookkeeping afresh.
            print(f"dev set changed from {state.get('dev', 'tatoeba')} to {args.dev}: best.pt will be replaced by the next epoch")
            best_dev, bad_epochs = float("inf"), 0

    for epoch in range(first_epoch, args.epochs + 1):
        start = time.time()
        train_batches = make_batches(train, args.max_tokens, rng)
        train_loss, train_acc = run_epoch(model, train, train_batches, device, args.label_smoothing, optimizer, schedule)
        # Dev loss without label smoothing, so exp(loss) is a true perplexity.
        dev_loss, dev_acc = run_epoch(model, dev, dev_batches, device, label_smoothing=0.0)
        elapsed = time.time() - start

        improved = dev_loss < best_dev
        print(
            f"epoch {epoch:3d} | train loss {train_loss:.3f} acc {train_acc:.1%} | "
            f"dev loss {dev_loss:.3f} ppl {math.exp(dev_loss):6.2f} acc {dev_acc:.1%} | "
            f"lr {optimizer.param_groups[0]['lr']:.2e} | {elapsed:.0f}s{' *' if improved else ''}"
        )
        history.append(dict(epoch=epoch, step=step, train_loss=train_loss, dev=args.dev, dev_loss=dev_loss, dev_acc=dev_acc, seconds=elapsed))

        if improved:
            best_dev, bad_epochs = dev_loss, 0
            torch.save(
                {"model": model.state_dict(), "config": model.config, "direction": args.direction, "tokenizer": str(args.tokenizer), "epoch": epoch, "dev": args.dev, "dev_loss": dev_loss},
                args.out_dir / "best.pt",
            )
        else:
            bad_epochs += 1

        # Everything needed to continue exactly here, saved every epoch.
        # Written to a temporary file first so a crash mid-save can't corrupt it.
        torch.save(
            {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": model.config, "direction": args.direction,
             "tokenizer": str(args.tokenizer), "epoch": epoch, "step": step, "dev": args.dev, "best_dev": best_dev, "bad_epochs": bad_epochs,
             "history": history, "rng": rng.getstate()},
            last_path.with_suffix(".tmp"),
        )
        last_path.with_suffix(".tmp").replace(last_path)
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2))

        # Show a few translations every few epochs to see quality change.
        if epoch == 1 or epoch % (20 if overfit else 5) == 0 or (not overfit and bad_epochs >= args.patience):
            for ex, hyp in zip(samples, translate_examples(model, sp, samples, device)):
                print(f"    src: {ex.src_text}\n    ref: {ex.tgt_text}\n    out: {hyp}")

        if overfit and train_acc > 0.995:
            print("Training accuracy above 99.5%, stopping.")
            break
        if not overfit and bad_epochs >= args.patience:
            print(f"No dev improvement for {args.patience} epochs, stopping.")
            break

    (args.out_dir / "history.json").write_text(json.dumps(history, indent=2))

    if overfit:
        outputs = translate_examples(model, sp, train, device)
        exact = sum(out == ex.tgt_text for out, ex in zip(outputs, train)) / len(train)
        print(f"\nOverfit check: {exact:.1%} of the {len(train)} training pairs are reproduced exactly by greedy decoding.")
        print("PASS: the model can learn. Next: python train.py" if exact > 0.9 else "FAIL: a correct model should memorise this; look for a bug.")
    elif math.isinf(best_dev):
        print(f"\nNo epochs left to run (already at epoch {first_epoch - 1}); raise --epochs to train further.")
    else:
        print(f"\nBest dev loss on {args.dev}: {best_dev:.3f} (perplexity {math.exp(best_dev):.2f}). Next: python evaluate.py --model {args.out_dir}/best.pt")


if __name__ == "__main__":
    main()

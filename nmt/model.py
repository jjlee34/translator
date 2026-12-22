"""An encoder-decoder Transformer, written out layer by layer.

Following "Attention Is All You Need" (Vaswani et al., 2017), with two
common modern changes:
  - Pre-LayerNorm: normalise *before* each sub-layer, not after. It trains
    more stably, which matters when you are learning and tuning by hand.
  - Tied embeddings: the source embedding, target embedding and output
    projection share one matrix. Possible because the vocabulary is joint,
    and it removes ~2/3 of the embedding parameters.

Shapes used in comments: B = batch size, S = source length,
T = target length, D = d_model, H = number of heads.
"""

import math

import torch
import torch.nn as nn

from nmt.data import PAD


class MultiHeadAttention(nn.Module):
    """Each position builds a query and compares it with every key; the
    softmax of those scores weights the values. Several heads do this in
    parallel on D/H-sized slices, so each can attend to different things."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """query: (B, Tq, D). key_value: (B, Tk, D).
        mask: bool, broadcastable to (B, H, Tq, Tk); True = may attend."""
        B, Tq, D = query.shape
        Tk = key_value.shape[1]

        def split_heads(x: torch.Tensor, length: int) -> torch.Tensor:
            return x.view(B, length, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, len, D/H)

        q = split_heads(self.q_proj(query), Tq)
        k = split_heads(self.k_proj(key_value), Tk)
        v = split_heads(self.v_proj(key_value), Tk)

        # Scaling by sqrt(d_head) keeps the dot products from growing with
        # dimension, which would push softmax into near one-hot outputs.
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)  # (B, H, Tq, Tk)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = self.dropout(scores.softmax(dim=-1))
        out = (weights @ v).transpose(1, 2).reshape(B, Tq, D)  # merge heads back
        return self.out_proj(out)


class FeedForward(nn.Module):
    """Applied to each position independently: expand, non-linearity, project back."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.dropout(self.self_attn(h, h, src_mask))  # every source token sees every other
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, tgt_mask: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.dropout(self.self_attn(h, h, tgt_mask))  # only earlier target tokens
        x = x + self.dropout(self.cross_attn(self.norm2(x), memory, src_mask))  # look at the source
        x = x + self.dropout(self.ff(self.norm3(x)))
        return x


def sinusoidal_positions(max_len: int, d_model: int) -> torch.Tensor:
    """Attention ignores order, so add a position signal: sines and cosines
    of different frequencies, one pattern per position."""
    pos = torch.arange(max_len).unsqueeze(1)
    freq = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe


class Transformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_len: int = 256,
    ):
        super().__init__()
        # Saved in checkpoints so the model can be rebuilt for translation.
        self.config = dict(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff, dropout=dropout, max_len=max_len)
        self.d_model = d_model

        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        nn.init.normal_(self.embed.weight, std=d_model**-0.5)
        self.register_buffer("positions", sinusoidal_positions(max_len, d_model), persistent=False)
        self.dropout = nn.Dropout(dropout)

        self.encoder = nn.ModuleList(EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.decoder = nn.ModuleList(DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        # Pre-LN layers leave the residual stream un-normalised; normalise once at the end.
        self.encoder_norm, self.decoder_norm = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

        self.output = nn.Linear(d_model, vocab_size, bias=False)
        self.output.weight = self.embed.weight  # tied

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        # Embeddings are initialised small (std 1/sqrt(D)); scaling by sqrt(D)
        # brings them to the same size as the position signal.
        x = self.embed(ids) * math.sqrt(self.d_model) + self.positions[: ids.shape[1]]
        return self.dropout(x)

    def encode(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """src: (B, S) -> memory (B, S, D) and the source padding mask."""
        src_mask = (src != PAD)[:, None, None, :]  # (B, 1, 1, S): don't attend to padding
        x = self.embed_tokens(src)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return self.encoder_norm(x), src_mask

    def decode(self, tgt_in: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        """tgt_in: (B, T) -> logits (B, T, vocab)."""
        T = tgt_in.shape[1]
        causal = torch.ones(T, T, dtype=torch.bool, device=tgt_in.device).tril()  # position t sees 0..t
        tgt_mask = causal[None, None, :, :] & (tgt_in != PAD)[:, None, None, :]  # (B, 1, T, T)
        x = self.embed_tokens(tgt_in)
        for layer in self.decoder:
            x = layer(x, memory, tgt_mask, src_mask)
        return self.output(self.decoder_norm(x))

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)


@torch.no_grad()
def greedy_decode(model: Transformer, src: torch.Tensor, max_new_tokens: int | None = None) -> list[list[int]]:
    """Translate a batch by picking the most likely token at each step.

    Simple but not optimal: one early mistake can't be undone. Beam search
    (keeping the k best partial translations) fixes this and comes next.
    For clarity the whole target prefix is re-run each step; real systems
    cache past keys/values instead.
    """
    from nmt.data import BOS, EOS

    model.eval()
    memory, src_mask = model.encode(src)
    B = src.shape[0]
    limit = min(max_new_tokens or src.shape[1] * 2 + 10, model.config["max_len"] - 1)
    ys = torch.full((B, 1), BOS, dtype=torch.long, device=src.device)
    finished = torch.zeros(B, dtype=torch.bool, device=src.device)
    for _ in range(limit):
        next_token = model.decode(ys, memory, src_mask)[:, -1].argmax(dim=-1)
        next_token = next_token.masked_fill(finished, PAD)  # finished rows just get padding
        ys = torch.cat([ys, next_token[:, None]], dim=1)
        finished |= next_token == EOS
        if finished.all():
            break

    results = []
    for row in ys[:, 1:].tolist():
        results.append(row[: row.index(EOS)] if EOS in row else row)
    return results


@torch.no_grad()
def beam_search(
    model: Transformer,
    src: torch.Tensor,
    beam_size: int = 5,
    length_penalty: float = 1.0,
    no_repeat_ngram: int = 0,
    max_new_tokens: int | None = None,
) -> list[list[int]]:
    """Translate a batch, keeping the `beam_size` best partial translations
    ("beams") per sentence at every step instead of only the single best.

    Each step, every beam is extended by every vocabulary token; of those
    beam_size x vocab candidates the beam_size with the highest total
    log-probability survive. A beam that produces </s> is finished and keeps
    its score from then on.

    length_penalty: log-probabilities are negative, so every extra token
    lowers a translation's total and raw scores favour short outputs. The
    final choice divides each score by length ** length_penalty
    (0 = no correction, 1 = average log-probability per token).

    no_repeat_ngram: if > 0, forbid any n-gram from appearing twice; a crude
    but effective fix for loops like "stopped stopped stopped".

    The beams of all sentences are stacked into one (batch * beam) tensor,
    so the whole batch runs on the GPU at once.
    """
    from nmt.data import BOS, EOS

    model.eval()
    B, k = src.shape[0], beam_size
    memory, src_mask = model.encode(src)
    memory = memory.repeat_interleave(k, dim=0)  # (B*k, S, D): one copy per beam
    src_mask = src_mask.repeat_interleave(k, dim=0)
    limit = min(max_new_tokens or src.shape[1] * 2 + 10, model.config["max_len"] - 1)

    ys = torch.full((B * k, 1), BOS, dtype=torch.long, device=src.device)
    # All beams start identical; give all but the first -inf so step one
    # picks k *different* tokens instead of the same token k times.
    scores = torch.zeros(B, k, device=src.device)
    scores[:, 1:] = float("-inf")
    finished = torch.zeros(B * k, dtype=torch.bool, device=src.device)

    for _ in range(limit):
        log_probs = model.decode(ys, memory, src_mask)[:, -1].log_softmax(dim=-1)  # (B*k, V)

        if no_repeat_ngram > 0 and ys.shape[1] >= no_repeat_ngram:
            n = no_repeat_ngram
            for row, seq in enumerate(ys.tolist()):
                prefix = seq[-(n - 1):] if n > 1 else []
                banned = [seq[i + n - 1] for i in range(len(seq) - n + 1) if seq[i : i + n - 1] == prefix]
                log_probs[row, banned] = float("-inf")

        # A finished beam may only add padding, at no cost, so it survives
        # with its score unchanged.
        log_probs[finished] = float("-inf")
        log_probs[finished, PAD] = 0.0

        V = log_probs.shape[-1]
        candidates = (scores.view(-1, 1) + log_probs).view(B, k * V)
        scores, flat_idx = candidates.topk(k, dim=-1)  # best k per sentence
        beam_idx, token = flat_idx // V, flat_idx % V  # which beam it extends, with which token

        rows = (torch.arange(B, device=src.device)[:, None] * k + beam_idx).view(-1)
        ys = torch.cat([ys[rows], token.view(-1, 1)], dim=1)
        finished = finished[rows] | (token.view(-1) == EOS)
        if finished.all():
            break

    # Pick each sentence's best beam by length-normalised score.
    lengths = (ys[:, 1:] != PAD).sum(dim=1).clamp(min=1).float()
    normalized = scores.view(-1) / lengths.pow(length_penalty)
    best = normalized.view(B, k).argmax(dim=-1)

    results = []
    for b, j in enumerate(best.tolist()):
        seq = [t for t in ys[b * k + j, 1:].tolist() if t != PAD]
        results.append(seq[: seq.index(EOS)] if EOS in seq else seq)
    return results

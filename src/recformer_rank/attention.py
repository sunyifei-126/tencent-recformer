"""Gated attention with ordinal and absolute-time rotary heads."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Position(NamedTuple):
    index: Tensor  # [batch, length], zero-based inside each domain
    time: Tensor  # [batch, length], integer seconds, zero for padding


class KV(NamedTuple):
    k: Tensor
    v: Tensor
    valid: Tensor

    def select(self, owner):
        return KV(*(t.index_select(0, owner) for t in self))


def heads(x, h):
    return x.unflatten(-1, (h, -1)).transpose(1, 2)


def rotate(x, pos, mode):
    """Eq. 8. Keep integer seconds until division and compute angles in float64."""
    if mode == "none":
        return x
    _, h, _, w = x.shape
    units = (1, 60, 3600, 86400)
    split = h // 2
    indices = []
    for a in range(h):
        if a < split:
            idx = pos.index if mode != "time" else torch.zeros_like(pos.time)
        else:
            step = units[(a - split) % len(units)]
            idx = pos.time // step if mode != "position" else torch.zeros_like(pos.time)
        indices.append(idx)
    theta = 10000.0 ** (-torch.arange(0, w, 2, device=x.device, dtype=torch.float64) / w)
    angles = torch.stack(indices, dim=1).double()[..., None] * theta
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


def masked_softmax(logits, valid):
    # A finite floor and post-mask define a zero vector for an entirely empty row.
    minimum = torch.finfo(logits.dtype).min
    return logits.masked_fill(~valid, minimum).softmax(-1).masked_fill(~valid, 0)


def attend(q, kv, window=None):
    """Return [B,Lq,D]. For newest-first history, earlier times have larger indices."""
    k, v, valid = kv
    scale = 1 / math.sqrt(q.size(-1))
    if window is None:
        weights = masked_softmax((q @ k.transpose(-1, -2)) * scale, valid[:, None, None, :])
        context = weights @ v
    else:
        # Each query reads itself and at most W chronologically older neighbors.
        w = min(window, k.size(2) - 1)

        def spans(t):
            return F.pad(t, (0, 0, 0, w)).unfold(2, w + 1, 1).transpose(-1, -2)

        scores = (q.unsqueeze(-2) * spans(k)).sum(-1) * scale
        mask = F.pad(valid, (0, w)).unfold(1, w + 1, 1)
        weights = masked_softmax(scores, mask[:, None])
        context = (weights.unsqueeze(-1) * spans(v)).sum(-2)
    return context.transpose(1, 2).flatten(2)


class TokenLinear(nn.Module):
    """One matrix per non-sequential token, shared over candidates."""

    def __init__(self, n, d):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n, d, d))
        nn.init.uniform_(self.weight, -1 / math.sqrt(d), 1 / math.sqrt(d))

    def forward(self, x):
        return torch.einsum("bnd,nde->bne", x, self.weight)


class Attention(nn.Module):
    def __init__(self, c, heterogeneous=False):
        super().__init__()
        d = c.width
        self.heads = c.heads
        self.rotary = c.rotary

        def project():
            if heterogeneous and c.per_token:
                return TokenLinear(4, d)
            return nn.Linear(d, d, bias=False)

        self.query = project()
        self.gate = project()
        self.output = project()
        self.key = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)

    def encode(self, x, valid, pos=None):
        key = heads(self.key(x), self.heads)
        if pos is not None:
            key = rotate(key, pos, self.rotary)
        return KV(key, heads(self.value(x), self.heads), valid)

    def read(self, x, kv, pos=None, window=None):
        q = heads(self.query(x), self.heads)
        if pos is not None:
            q = rotate(q, pos, self.rotary)
        context = attend(q, kv, window)
        return self.output(self.gate(x).sigmoid() * context)

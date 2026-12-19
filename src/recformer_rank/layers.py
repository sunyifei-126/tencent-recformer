"""Domain encoders, joint memory attention and per-token expert routing."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention import KV, Attention, Position, masked_softmax


def mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, outputs))


def clear_padding(x, valid):
    return x.masked_fill(~valid[..., None], 0.0)


class SequenceTokenizer(nn.Module):
    def __init__(self, inputs, d):
        super().__init__()
        self.proj = nn.Linear(inputs, d)
        self.mix = nn.Sequential(nn.Linear(3, 6), nn.GELU(), nn.Linear(6, 1))
        self.gate = nn.Linear(2 * d, d)

    def forward(self, x, valid, local=True):
        base = clear_padding(self.proj(x), valid)
        if not local:
            return base
        windows = F.pad(base, (0, 0, 1, 1)).unfold(1, 3, 1)  # [B,L,D,3]
        mixed = self.mix(windows).squeeze(-1)
        gamma = self.gate(torch.cat([base, mixed], dim=-1)).sigmoid()
        return clear_padding(base + gamma * (mixed - base), valid)


def segments(length):
    """Recent-to-old widths 2, 4, 8, ... with a possibly partial final segment."""
    start, size = 0, 2
    while start < length:
        yield slice(start, min(start + size, length))
        start += size
        size *= 2


class SegmentPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)

    def weights(self, query, keys, pos, owner):
        """Yield a segment slice and its candidate-specific attention weights."""
        q = self.q(query)[:, None]
        score = (q * keys.index_select(0, owner)).sum(-1) / q.size(-1) ** 0.5
        valid = pos.time.index_select(0, owner) > 0
        for s in segments(keys.size(1)):
            yield s, masked_softmax(score[:, s], valid[:, s])

    def forward(self, query, tokens, keys, pos, owner):
        # Use the pre-DASE tokens as values. Never normalize across segments.
        values = tokens.index_select(0, owner)
        pooled, starts = [], []
        for s, weights in self.weights(query, keys, pos, owner):
            pooled.append((weights[..., None] * values[:, s]).sum(1))
            starts.append(s.start)
        memory_pos = Position(*(v[:, starts].index_select(0, owner) for v in pos))
        return torch.stack(pooled, dim=1), memory_pos


class DomainEncoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn = Attention(c)
        self.pre = nn.LayerNorm(c.width)
        self.ff = nn.Sequential(nn.LayerNorm(c.width), mlp(c.width, c.width * 2, c.width))

    def forward(self, x, pos, window):
        valid = pos.time > 0
        z = self.pre(x)
        x = x + self.attn.read(z, self.attn.encode(z, valid, pos), pos, window)
        return clear_padding(x + self.ff(x), valid)


def pair(factory):
    return nn.ModuleList(factory() for _ in range(2))


class TargetEncoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cross = pair(lambda: Attention(c))
        self.joint = pair(lambda: Attention(c))
        self.ff = pair(
            lambda: nn.Sequential(nn.LayerNorm(c.width), mlp(c.width, 2 * c.width, c.width))
        )

    def forward(self, mem, pos, fields):
        all_fields = torch.ones(fields.shape[:2], device=fields.device, dtype=torch.bool)
        updated = []
        for m, p, attn in zip(mem, pos, self.cross, strict=True):
            # Eq. 9. The memory is the query.
            z = m + attn.read(m, attn.encode(fields, all_fields))
            updated.append(clear_padding(z, p.time > 0))
        parts = [
            a.encode(z, p.time > 0, p) for a, z, p in zip(self.joint, updated, pos, strict=True)
        ]
        # Eq. 10. Project each domain separately before the joint softmax.
        union = KV(
            torch.cat([x.k for x in parts], 2),
            torch.cat([x.v for x in parts], 2),
            torch.cat([x.valid for x in parts], 1),
        )
        result = []
        for z, p, attn, ff in zip(updated, pos, self.joint, self.ff, strict=True):
            z = z + attn.read(z, union, p)
            result.append(clear_padding(z + ff(z), p.time > 0))
        return result


def mix_tokens(x):
    # Redistribute equal channel groups across tokens. This transpose is involutive.
    n = x.size(1)
    return x.unflatten(-1, (n, -1)).transpose(1, 2).flatten(2)


class SparseExperts(nn.Module):
    def __init__(self, d, count, k):
        super().__init__()
        self.shared = mlp(d, 2 * d, d)
        self.router = nn.Linear(d, count, bias=False)
        self.routed = nn.ModuleList(mlp(d, 2 * d, d) for _ in range(count))
        self.k = k
        self.register_buffer("bias", torch.zeros(count))

    def forward(self, x):
        probability = self.router(x).softmax(-1)
        selected = (probability.detach() + self.bias).topk(self.k, dim=-1).indices
        # Only unbiased probabilities contribute to mixture weights and gradients.
        gates = probability.gather(1, selected)
        result = self.shared(x)
        for i, expert in enumerate(self.routed):
            rows, col = torch.where(selected == i)
            if len(rows):
                y = expert(x.index_select(0, rows)) * gates[rows, col, None]
                result = result.index_add(0, rows, y)
        counts = selected.flatten().bincount(minlength=len(self.routed))
        return result, counts

    @torch.no_grad()
    def balance(self, counts, step):
        self.bias.add_(step * (counts.float().mean() - counts).sign())


class Decoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.raw = pair(lambda: Attention(c, heterogeneous=True))
        self.memory = Attention(c, heterogeneous=True)
        self.norms = nn.ModuleList(nn.LayerNorm(c.width) for _ in range(3))
        self.experts = nn.ModuleList(
            SparseExperts(c.width, c.experts, c.top_k) for _ in range(4)
        )

    def forward(self, n, raw, owner, mem, positions, now):
        # HCA uses one ordinal origin and the request timestamp for all queries.
        clock = now.index_select(0, owner)[:, None].expand(-1, n.size(1))
        qpos = Position(torch.zeros_like(clock), clock)
        update = sum(
            a.read(n, kv.select(owner), qpos) for a, kv in zip(self.raw, raw, strict=True)
        )
        if mem is not None:
            pos = Position(*(torch.cat(parts, 1) for parts in zip(*positions, strict=True)))
            kv = self.memory.encode(torch.cat(mem, 1), pos.time > 0, pos)
            update = update + self.memory.read(n, kv, qpos)
        x = n + update
        z = self.norms[1](x + mix_tokens(self.norms[0](x)))
        values, counts = zip(
            *(expert(z[:, j]) for j, expert in enumerate(self.experts)), strict=True
        )
        return self.norms[2](z + torch.stack(values, 1)), torch.stack(counts)

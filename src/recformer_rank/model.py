"""RecFormer with a reusable user-side computation graph."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .attention import KV, Position
from .data import FIELDS
from .layers import (
    Decoder,
    DomainEncoder,
    SegmentPool,
    SequenceTokenizer,
    TargetEncoder,
    mlp,
    pair,
)


@dataclass(frozen=True)
class Config:
    width: int = 32
    heads: int = 4
    depth: int = 2
    history: int = 64
    window: int = 16
    experts: int = 3
    top_k: int = 2
    rotary: str = "both"
    dase: str = "domain"
    memory: str = "target"
    auto_split: bool = True
    local_mix: bool = True
    per_token: bool = True

    def __post_init__(self):
        if self.heads < 2 or self.width < 4 or self.width % 4 or self.width % (2 * self.heads):
            raise ValueError(
                "need at least two heads, even head width and four equal channel groups"
            )
        if (
            min(self.history, self.depth) < 1
            or self.window < 0
            or not 1 <= self.top_k <= self.experts
        ):
            raise ValueError("invalid depth, history, window or routing settings")
        if self.dase not in ("domain", "full", "window", "none") or self.memory not in (
            "target",
            "pool",
            "none",
        ):
            raise ValueError("invalid encoder configuration")
        if self.rotary not in ("both", "none", "position", "time"):
            raise ValueError("unknown rotary mode")


class FieldTokenizer(nn.Module):
    def __init__(self, c, sizes):
        super().__init__()
        d = c.width
        self.projections = nn.ModuleList(
            mlp(n, d, d) for n in (sizes[0], sizes[1] + sizes[2], sizes[3], sizes[4] + sizes[5])
        )
        self.enhance = mlp(sum(sizes), 2 * d, 4 * d) if c.auto_split else None
        self.alpha = nn.Parameter(torch.zeros(4, 1), requires_grad=c.auto_split)
        self.target = nn.Linear(sum(sizes[3:]), d)

    def forward(self, e):
        groups = [e[0], torch.cat(e[1:3], -1), e[3], torch.cat(e[4:], -1)]
        n = torch.stack([proj(x) for proj, x in zip(self.projections, groups, strict=True)], 1)
        if self.enhance is not None:
            delta = self.enhance(torch.cat(e, -1)).reshape_as(n)
            n = n + self.alpha * delta
        return n, self.target(torch.cat(e[3:], -1))


class UserState(NamedTuple):
    now: Tensor
    tokens: list[Tensor]
    keys: list[Tensor]
    positions: list[Position]
    layers: list[list[KV]]


class Output(NamedTuple):
    logits: Tensor
    tokens: Tensor
    counts: Tensor


class RecFormer(nn.Module):
    def __init__(self, c, vocab):
        super().__init__()
        self.config = c
        d = c.width
        # Two capacity tiers. Share candidate attribute tables with behavior events.
        sizes = (d // 2, d // 4, d // 4, d // 2, d // 4, d // 4)
        self.tables = nn.ModuleList(
            nn.Embedding(len(vocab[k]) + 2, w, padding_idx=0)
            for k, w in zip(FIELDS, sizes, strict=True)
        )
        self.fields = FieldTokenizer(c, sizes)
        self.seq = pair(lambda: SequenceTokenizer(sum(sizes[3:]), d))
        self.pool = pair(lambda: SegmentPool(d))
        self.dase = nn.ModuleList(pair(lambda: DomainEncoder(c)) for _ in range(c.depth))
        self.tase = nn.ModuleList(TargetEncoder(c) for _ in range(c.depth))
        self.decoders = nn.ModuleList(Decoder(c) for _ in range(c.depth))
        self.head = mlp(4 * d, d, 1)

    def encode_user(self, histories, now):
        """Compute once per request. No candidate IDs or candidate count are needed."""
        c = self.config
        tokens, positions, keys = [], [], []
        for r, h in enumerate(histories):
            index = torch.arange(h.times.size(1), device=h.times.device).expand_as(h.times)
            positions.append(Position(index, h.times))
            e = torch.cat([self.tables[j + 3](h.ids[..., j]) for j in range(3)], -1)
            s = self.seq[r](e, h.valid, c.local_mix)
            tokens.append(s)
            keys.append(self.pool[r].k(s))
        states = tokens
        layers = []
        for encoders, decoder in zip(self.dase, self.decoders, strict=True):
            if c.dase != "none":
                states = [
                    block(
                        s,
                        p,
                        c.window
                        if c.dase == "window" or (c.dase == "domain" and r == 1)
                        else None,
                    )
                    for r, (s, p, block) in enumerate(
                        zip(states, positions, encoders, strict=True)
                    )
                ]
            layers.append(
                [
                    a.encode(s, p.time > 0, p)
                    for a, s, p in zip(decoder.raw, states, positions, strict=True)
                ]
            )
        return UserState(now, tokens, keys, positions, layers)

    def tokenize(self, fields):
        return self.fields([t(fields[:, j]) for j, t in enumerate(self.tables)])

    def score(self, state, fields, owner):
        """Packed fields [C,6], owner [C] maps each candidate to its request."""
        n, q = self.tokenize(fields)
        mem = pos = None
        if self.config.memory != "none":
            pairs = [
                pool(q, s, k, p, owner)
                for pool, s, k, p in zip(
                    self.pool, state.tokens, state.keys, state.positions, strict=True
                )
            ]
            mem, pos = zip(*pairs, strict=True)
        counts = []
        for raw, encoder, decoder in zip(state.layers, self.tase, self.decoders, strict=True):
            if self.config.memory == "target":
                mem = encoder(mem, pos, n)
            n, load = decoder(n, raw, owner, mem, pos, state.now)
            counts.append(load)
        return Output(self.head(n.flatten(1)).squeeze(-1), n, torch.stack(counts))

    def forward(self, batch):
        state = self.encode_user(batch.histories, batch.now)
        return self.score(state, batch.fields, batch.owner)

    @torch.no_grad()
    def balance(self, counts, step=0.001):
        for layer, loads in zip(self.decoders, counts, strict=True):
            for router, load in zip(layer.experts, loads, strict=True):
                router.balance(load, step)

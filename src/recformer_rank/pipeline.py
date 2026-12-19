"""Candidate scoring, train-only vocabulary fitting and offline teacher caching."""

import math
import random
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import fingerprint, pack, validate, vocabulary
from .distill import Distillation
from .model import Config, RecFormer


def save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def auc(logits, labels):
    """Tie-aware ROC AUC. Return None if there are no positive-negative pairs."""
    positive = labels == 1
    n = int(positive.sum())
    if not n or n == len(labels):
        return None
    _, idx = torch.unique(logits, sorted=True, return_inverse=True)
    negatives = idx[~positive].bincount(minlength=int(idx.max()) + 1).double()
    credit = negatives.cumsum(0) - 0.5 * negatives
    return (credit[idx[positive]].sum() / (n * (len(labels) - n))).item()


class Ranker:
    def __init__(self, model, vocab):
        self.model = model.eval()
        self.vocab = vocab

    def save(self, path):
        # Only parameters used for ranking survive the training boundary.
        save(
            path,
            {
                "version": 1,
                "config": asdict(self.model.config),
                "vocab": self.vocab,
                "model": self.model.state_dict(),
            },
        )

    @classmethod
    def load(cls, path):
        state = load(path)
        if state.get("version") != 1:
            raise ValueError("unsupported checkpoint")
        model = RecFormer(Config(**state["config"]), state["vocab"])
        model.load_state_dict(state["model"])
        return cls(model, state["vocab"])

    @torch.no_grad()
    def infer(self, rows, batch_size=16, chunk=128):
        if min(batch_size, chunk) < 1 or not rows:
            raise ValueError("nonempty input and positive batch sizes required")
        logits, hidden = [], []
        for start in range(0, len(rows), batch_size):
            batch = pack(
                rows[start : start + batch_size], self.vocab, self.model.config.history
            )
            state = self.model.encode_user(batch.histories, batch.now)
            for fields, owner in zip(
                batch.fields.split(chunk), batch.owner.split(chunk), strict=True
            ):
                result = self.model.score(state, fields, owner)
                logits.append(result.logits)
                hidden.append(result.tokens.mean(1))
        return torch.cat(logits), torch.cat(hidden)

    def cache(self, rows, path):
        validate(rows, True)
        logits, hidden = self.infer(rows)
        save(path, {"digest": fingerprint(rows), "logits": logits, "hidden": hidden})
        return {"candidates": len(logits), "width": hidden.size(-1)}

    def predict(self, rows, chunk=128):
        logits, _ = self.infer(rows, chunk=chunk)
        output = []
        offset = 0
        for row in rows:
            ads = row["candidates"]
            scores = logits[offset : offset + len(ads)]
            order = scores.argsort(descending=True, stable=True).tolist()
            probabilities = scores.sigmoid().tolist()
            output.append(
                {
                    "ranking": [
                        {"index": j, "item": ads[j]["item"], "p": probabilities[j]}
                        for j in order
                    ]
                }
            )
            offset += len(ads)
        return output

    def evaluate(self, rows):
        validate(rows, True)
        scores, _ = self.infer(rows)
        labels = torch.tensor(
            [a["label"] for r in rows for a in r["candidates"]], dtype=scores.dtype
        )
        return {
            "requests": len(rows),
            "candidates": len(scores),
            "auc": auc(scores, labels),
            "log_loss": F.binary_cross_entropy_with_logits(scores, labels).item(),
            "brier": (scores.sigmoid() - labels).square().mean().item(),
        }


def check_cache(cache, rows, total):
    if cache.get("digest") != fingerprint(rows):
        raise ValueError("teacher cache and training rows differ")
    z, h = cache["logits"], cache["hidden"]
    if (
        z.shape != (total,)
        or h.ndim != 2
        or len(h) != total
        or not h.size(1)
        or not z.isfinite().all()
        or not h.isfinite().all()
    ):
        raise ValueError("invalid cached teacher outputs")


def train(
    rows,
    config=None,
    *,
    cache=None,
    epochs=3,
    batch_size=16,
    lr=0.002,
    seed=19,
    kd=0.5,
    hidden=0.1,
    balance=0.001,
):
    if config is None:
        config = Config()
    if (
        min(epochs, batch_size) < 1
        or lr <= 0
        or min(kd, hidden, balance) < 0
        or not all(map(math.isfinite, (lr, kd, hidden, balance)))
    ):
        raise ValueError("invalid training settings")
    vocab = vocabulary(rows)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = RecFormer(config, vocab)
    params = list(model.parameters())
    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + len(row["candidates"]))
    if cache is not None:
        check_cache(cache, rows, offsets[-1])
        extra = Distillation(config, cache["hidden"].size(1))
        params.extend(extra.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr)
    log = []
    order = list(range(len(rows)))
    for epoch in range(epochs):
        rng.shuffle(order)
        totals = {"bce": 0.0, "total": 0.0}
        for start in range(0, len(rows), batch_size):
            indices = order[start : start + batch_size]
            batch = pack([rows[i] for i in indices], vocab, config.history, True)
            optimizer.zero_grad(set_to_none=True)
            out = model(batch)
            bce = F.binary_cross_entropy_with_logits(out.logits, batch.labels)
            loss = bce
            losses = {"bce": bce}
            if cache is not None:
                # The teacher cache is in input order, but whole requests are shuffled.
                idx = [j for i in indices for j in range(offsets[i], offsets[i + 1])]
                soft, align = extra(out.tokens, cache["logits"][idx], cache["hidden"][idx])
                losses.update(kl=soft, alignment=align)
                loss = loss + kd * soft + hidden * align
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=True)
            optimizer.step()
            model.balance(out.counts, balance)
            losses["total"] = loss
            for name, value in losses.items():
                totals[name] = (
                    totals.get(name, 0.0) + value.item() * len(batch.labels) / offsets[-1]
                )
        log.append({"epoch": epoch + 1, **totals})
    return Ranker(model, vocab), log

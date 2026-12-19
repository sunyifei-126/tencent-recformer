"""Request-shaped data with packed candidates and padded behavior histories."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

DOMAINS = ("primary", "auxiliary")
ATTRS = ("item", "brand", "category")
FIELDS = ("user", "slot", "hour", *ATTRS)


def read(path):
    with Path(path).open(encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError("empty request file")
    return rows


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)


def fingerprint(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(
            json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        )
        digest.update(b"\n")
    return digest.hexdigest()


def _fields(obj, fields):
    if not isinstance(obj, dict) or any(
        not isinstance(obj.get(k), str) or not obj[k] for k in fields
    ):
        raise ValueError(f"expected nonempty strings for {fields}")


def timestamp(row):
    t = row.get("ts")
    if type(t) is not int or not 0 < t < 10**12:
        raise ValueError("ts must be positive integer Unix seconds")
    return t


def validate(rows, supervised=False):
    if not rows:
        raise ValueError("no requests")
    for r in rows:
        _fields(r, ("user", "slot"))
        now = timestamp(r)
        for name in DOMAINS:
            if not isinstance(r.get(name), list):
                raise ValueError("each history must be an array")
            for event in r[name]:
                _fields(event, ATTRS)
                if timestamp(event) >= now:
                    raise ValueError("history must precede the request")
        if not isinstance(r.get("candidates"), list) or not r["candidates"]:
            raise ValueError("need at least one candidate")
        for a in r["candidates"]:
            _fields(a, ATTRS)
            if supervised or "label" in a:
                if type(a.get("label")) is not int or a["label"] not in (0, 1):
                    raise ValueError("expected a binary label")


def vocabulary(rows):
    validate(rows, True)
    values = {k: set() for k in FIELDS}
    for r in rows:
        for k in ("user", "slot"):
            values[k].add(r[k])
        for name in (*DOMAINS, "candidates"):
            for a in r[name]:
                for k in ATTRS:
                    values[k].add(a[k])
    values["hour"] = {str(i) for i in range(24)}
    # PAD = 0 and OOV = 1. Item attributes share tables across all input roles.
    return {k: {v: i + 2 for i, v in enumerate(sorted(vals))} for k, vals in values.items()}


@dataclass
class History:
    ids: Tensor
    times: Tensor

    @property
    def valid(self):
        return self.times > 0


@dataclass
class Batch:
    histories: tuple[History, ...]
    now: Tensor
    fields: Tensor
    owner: Tensor
    labels: Tensor


def pack(rows, vocab, limit, supervised=False):
    validate(rows, supervised)
    if limit < 1:
        raise ValueError("positive history limit required")

    def attr(a):
        return [vocab[k].get(a[k], 1) for k in ATTRS]

    histories = []
    for name in DOMAINS:
        seqs = [sorted(r[name], key=lambda e: -e["ts"])[:limit] for r in rows]
        shape = (len(rows), max(1, max(map(len, seqs))))
        times = torch.zeros(shape, dtype=torch.long)
        ids = torch.zeros((*shape, 3), dtype=torch.long)
        for i, seq in enumerate(seqs):
            if seq:
                times[i, : len(seq)] = torch.tensor([e["ts"] for e in seq])
                ids[i, : len(seq)] = torch.tensor([attr(e) for e in seq])
        histories.append(History(ids, times))
    fields, owner, labels = [], [], []
    for i, r in enumerate(rows):
        context = [vocab[k].get(r[k], 1) for k in ("user", "slot")]
        context.append(vocab["hour"][str(r["ts"] // 3600 % 24)])
        for a in r["candidates"]:
            fields.append(context + attr(a))
            owner.append(i)
            labels.append(a.get("label", -1))
    return Batch(
        tuple(histories),
        torch.tensor([r["ts"] for r in rows]),
        torch.tensor(fields),
        torch.tensor(owner),
        torch.tensor(labels, dtype=torch.float32),
    )

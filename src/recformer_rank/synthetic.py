"""Deterministic synthetic impression slates for the command-line example."""

import math
import random
from pathlib import Path

from .data import write


def generate(out, train=128, valid=32, test=64, seed=19):
    rng = random.Random(seed)
    catalog = [
        {"item": prefix + str(i), "brand": brand, "category": cat}
        for cat, prefix, brand in (
            ("sport", "shoe", "pace"),
            ("books", "book", "ink"),
            ("home", "lamp", "ray"),
            ("audio", "mic", "wave"),
            ("garden", "pot", "sprout"),
            ("travel", "bag", "jet"),
        )
        for i in range(1, 9)
    ]

    def request(t):
        user = rng.randint(1, 24)
        taste = rng.randrange(6) if rng.random() < 0.5 else user % 6
        favorite = catalog[taste * 8]["category"]

        def history(n, prob):
            events = []
            stamp = t
            for _ in range(n):
                stamp -= rng.randint(1, 4000)
                event = (
                    catalog[8 * taste + rng.randrange(8)]
                    if rng.random() < prob
                    else rng.choice(catalog)
                )
                events.append({**event, "ts": stamp})
            return events

        primary = history(rng.randrange(10), 0.8)
        auxiliary = history(rng.randrange(26), 0.45)
        candidates = []
        for ad in rng.sample(catalog, rng.randint(2, 5)):
            logit = -1.7 + 2.4 * (ad["category"] == favorite) + 0.5 * (ad["brand"] == "pace")
            p = 1 / (1 + math.exp(-logit))
            candidates.append({**ad, "label": int(rng.random() < p)})
        return {
            "user": "u" + str(user),
            "slot": rng.choice(["home", "feed"]),
            "ts": t,
            "primary": primary,
            "auxiliary": auxiliary,
            "candidates": candidates,
        }

    if min(train, valid, test) < 1:
        raise ValueError("positive split sizes required")
    offset = 0
    sizes = {"train": train, "valid": valid, "test": test}
    for name, n in sizes.items():
        write(
            Path(out) / (name + ".jsonl"),
            (request(1700000000 + 60 * i) for i in range(offset, offset + n)),
        )
        offset += n
    return sizes

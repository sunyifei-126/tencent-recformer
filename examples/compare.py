"""Train matched variants and check a frozen teacher against two student runs."""

import argparse
from pathlib import Path

import torch

from recformer_rank.data import read, write
from recformer_rank.model import Config
from recformer_rank.pipeline import load, train


def run(data, out, seed=19, epochs=3):
    train_rows = read(Path(data) / "train.jsonl")
    test_rows = read(Path(data) / "test.jsonl")
    cache = Path(out) / "frozen.pt"
    reports = []
    variants = {
        "full": Config(),
        "no memory": Config(memory="none"),
        "pool only": Config(memory="pool"),
        "no DASE": Config(dase="none"),
        "no rotary": Config(rotary="none"),
        "shared QGO": Config(per_token=False),
        "small": Config(width=16, depth=1),
        "small + KD": Config(width=16, depth=1),
    }
    for name, config in variants.items():
        targets = load(cache) if name == "small + KD" else None
        ranker, _ = train(train_rows, config, seed=seed, epochs=epochs, cache=targets)
        if name == "full":
            ranker.cache(train_rows, cache)
        result = ranker.evaluate(test_rows)
        reports.append({"variant": name, "seed": seed, "epochs": epochs, **result})
    write(Path(out) / "comparison.jsonl", reports)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for r in run(**vars(args)):
        print(r)

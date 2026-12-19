"""Check that candidate chunking reuses every DASE layer and preserves scores."""

import argparse
import copy
from collections import Counter

import torch

from recformer_rank.data import read
from recformer_rank.pipeline import Ranker


def check(ranker, rows):
    hits = Counter()

    def count(module, inputs, output):
        hits[module] += 1

    handles = [
        layer.register_forward_hook(count) for block in ranker.model.dase for layer in block
    ]
    singles = []
    for row in rows:
        for ad in row["candidates"]:
            one = copy.copy(row)
            one["candidates"] = [ad]
            singles.append(one)
    try:
        packed, _ = ranker.infer(rows, batch_size=len(rows), chunk=1)
        shared = sum(hits.values())
        hits.clear()
        separate, _ = ranker.infer(singles, batch_size=1, chunk=1)
        isolated = sum(hits.values())
    finally:
        for handle in handles:
            handle.remove()
    torch.testing.assert_close(packed, separate, atol=1e-5, rtol=1e-5)
    return {
        "requests": len(rows),
        "candidates": len(singles),
        "shared_dase_calls": shared,
        "separate_dase_calls": isolated,
        "max_logit_difference": (packed - separate).abs().max().item(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    print(check(Ranker.load(a.checkpoint), read(a.data)))

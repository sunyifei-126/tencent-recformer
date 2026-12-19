"""Report the exact segment weights used by the initial memory aggregation."""

import argparse
import json

import torch

from recformer_rank.data import DOMAINS, pack, read
from recformer_rank.pipeline import Ranker


@torch.no_grad()
def inspect(ranker, row):
    model = ranker.model
    if model.config.memory == "none":
        raise ValueError("this model has no memory readout")
    data = pack([row], ranker.vocab, model.config.history)
    state = model.encode_user(data.histories, data.now)
    _, query = model.tokenize(data.fields)
    output = [{"item": ad["item"]} for ad in row["candidates"]]
    for r, name in enumerate(DOMAINS):
        events = sorted(row[name], key=lambda x: -x["ts"])[: model.config.history]
        for record in output:
            record[name] = []
        for s, weights in model.pool[r].weights(
            query, state.keys[r], state.positions[r], data.owner
        ):
            items = [e["item"] for e in events[s]]
            if items:
                for i, record in enumerate(output):
                    record[name].append({"items": items, "weights": weights[i].tolist()})
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = inspect(Ranker.load(args.checkpoint), read(args.data)[args.index])
    print(json.dumps(result, indent=2))

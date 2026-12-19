"""Train and serve RecFormer on multi-domain impression requests."""

import argparse
import json

import torch

from .data import read
from .model import Config
from .pipeline import Ranker, load, train
from .synthetic import generate


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    gen = subs.add_parser("generate", help="Create synthetic train, validation and test files")
    gen.add_argument("--out", required=True)
    for name, n in [("train", 128), ("valid", 32), ("test", 64), ("seed", 19)]:
        gen.add_argument("--" + name, type=int, default=n)
    fit = subs.add_parser("train", help="Fit a binary ranker with optional teacher supervision")
    for name in ("width", "heads", "depth", "history", "window", "experts", "top_k"):
        fit.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(Config, name))
    for name, n in [("batch-size", 16), ("epochs", 3), ("seed", 19)]:
        fit.add_argument("--" + name, type=int, default=n)
    for name, n in [("lr", 0.002), ("balance", 0.001), ("kd", 0.5), ("hidden", 0.1)]:
        fit.add_argument("--" + name, type=float, default=n)
    fit.add_argument("--cache", help="Use precomputed teacher targets")
    fit.add_argument("--rotary", choices=["both", "time", "position", "none"], default="both")
    fit.add_argument("--dase", choices=["domain", "full", "window", "none"], default="domain")
    fit.add_argument("--memory", choices=["target", "pool", "none"], default="target")
    for name in ("auto-split", "local-mix", "per-token"):
        fit.add_argument("--no-" + name, dest=name.replace("-", "_"), action="store_false")
    cache = subs.add_parser("cache", help="Freeze teacher logits and final token means")
    cache.add_argument("--out", required=True)
    pred = subs.add_parser("predict", help="Rank each request's candidates by probability")
    pred.add_argument("--chunk", type=int, default=128)
    ev = subs.add_parser("evaluate", help="Report AUC, log loss and Brier score")
    for cmd in (fit, cache, pred, ev):
        cmd.add_argument("--data", required=True)
        cmd.add_argument("--checkpoint", required=True)
    return p


def emit(x):
    print(json.dumps(x, ensure_ascii=False, allow_nan=False))


def main(argv=None):
    args = vars(parser().parse_args(argv))
    torch.set_num_threads(1)
    cmd = args.pop("command")
    if cmd == "generate":
        return emit(generate(**args))
    rows = read(args.pop("data"))
    path = args.pop("checkpoint")
    if cmd == "train":
        params = {k: args.pop(k) for k in Config.__dataclass_fields__}
        if args["cache"]:
            args["cache"] = load(args["cache"])
        ranker, log = train(rows, Config(**params), **args)
        ranker.save(path)
        return emit(log)
    ranker = Ranker.load(path)
    if cmd == "cache":
        return emit(ranker.cache(rows, args["out"]))
    if cmd == "evaluate":
        return emit(ranker.evaluate(rows))
    for result in ranker.predict(rows, **args):
        emit(result)

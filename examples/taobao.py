"""Convert a local slice of TaobaoAd CSV files into chronological CTR requests."""

import argparse
import csv
from bisect import bisect_left
from collections import defaultdict
from itertools import groupby
from pathlib import Path

from recformer_rank.data import validate, write


def scan(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def user(row):
    return row["user"] if "user" in row else row["user_id"]


def brand(row):
    value = row["brand"].strip()
    if value in {"", "NULL", "NaN", "\\N"}:
        return "<missing>"
    return value.removesuffix(".0")


def convert(folder, out, users=16, history=64):
    if min(users, history) < 1:
        raise ValueError("users and history must be positive")
    folder = Path(folder)
    selected = set()
    impressions = []
    wanted = set()
    for row in scan(folder / "raw_sample.csv"):
        uid = user(row)
        if len(selected) < users:
            selected.add(uid)
        if uid in selected:
            item = row["adgroup_id"]
            impressions.append((int(row["time_stamp"]), uid, row["pid"], item, int(row["clk"])))
            wanted.add(item)
    impressions.sort(key=lambda row: row[:3])
    times = sorted({r[0] for r in impressions})
    if len(times) < 3:
        raise ValueError("need at least three distinct impression timestamps")
    cut1 = max(1, min(len(times) - 2, len(times) * 8 // 10))
    cut2 = max(cut1 + 1, min(len(times) - 1, len(times) * 9 // 10))
    ads = {}
    for row in scan(folder / "ad_feature.csv"):
        item = row["adgroup_id"]
        if item in wanted:
            ads[item] = {"item": item, "brand": brand(row), "category": row["cate_id"]}
    if wanted - ads.keys():
        raise ValueError("ad metadata missing")
    browsing = defaultdict(list)
    for row in scan(folder / "behavior_log.csv"):
        uid = user(row)
        if uid in selected and row["btag"] in ("pv", "ipv"):
            category = row["cate"]
            browsing[uid].append(
                {
                    "item": "view-" + category,
                    "brand": brand(row),
                    "category": category,
                    "ts": int(row["time_stamp"]),
                }
            )
    for seq in browsing.values():
        seq.sort(key=lambda x: x["ts"])
    clicked = defaultdict(list)
    splits = {"train": [], "valid": [], "test": []}
    for ts, group in groupby(impressions, key=lambda row: row[0]):
        part = "train" if ts < times[cut1] else "valid" if ts < times[cut2] else "test"
        pending = []
        for (uid, slot), slate in groupby(group, key=lambda row: row[1:3]):
            seq = browsing[uid]
            end = bisect_left(seq, ts, key=lambda x: x["ts"])
            candidates = []
            for _, _, _, item, label in slate:
                candidates.append({**ads[item], "label": label})
                if label:
                    pending.append((uid, {**ads[item], "ts": ts}))
            splits[part].append(
                {
                    "user": uid,
                    "slot": slot,
                    "ts": ts,
                    "primary": clicked[uid][-history:],
                    "auxiliary": seq[max(0, end - history) : end],
                    "candidates": candidates,
                }
            )
        # Do not expose a simultaneous click to another slot at the same timestamp.
        for uid, event in pending:
            clicked[uid].append(event)
    for name, rows in splits.items():
        validate(rows, True)
        write(Path(out) / (name + ".jsonl"), rows)
    return {name: len(rows) for name, rows in splits.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("out")
    p.add_argument("--users", type=int, default=16)
    p.add_argument("--history", type=int, default=64)
    a = p.parse_args()
    print(convert(a.folder, a.out, a.users, a.history))

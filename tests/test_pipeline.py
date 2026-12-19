import copy
import json
import math
import runpy
from pathlib import Path

import pytest
import torch

from recformer_rank.cli import main
from recformer_rank.data import pack, read, vocabulary
from recformer_rank.distill import Distillation, alignment, bernoulli_kl
from recformer_rank.model import Config
from recformer_rank.pipeline import Ranker, auc, load, train


def test_pre_request_filter_and_recent_first(rows):
    vocab = vocabulary(rows)
    r = rows[0]
    ad = r["candidates"][0]
    t = r["ts"]
    r["primary"] = [{**ad, "ts": t - i} for i in (50, 1, 3, 2)]
    r["user"] = "unseen"
    r["auxiliary"] = []
    data = pack([r], vocab, 3)
    assert data.histories[0].times.tolist() == [[t - 1, t - 2, t - 3]]
    assert not data.histories[1].valid.any()
    assert (data.fields[:, 0] == 1).all()
    r["primary"][0]["ts"] = t
    with pytest.raises(ValueError, match="precede"):
        pack([r], vocab, 1)


def test_contract_failure(rows):
    vocab = vocabulary(rows)
    invalid = copy.deepcopy(rows[0])
    invalid["candidates"][0]["label"] = 1.5
    with pytest.raises(ValueError, match="binary"):
        pack([invalid], vocab, 10)
    invalid["candidates"] = []
    with pytest.raises(ValueError, match="candidate"):
        pack([invalid], vocab, 10)
    z = rows[0]["candidates"][0]
    del z["label"]
    assert pack(rows, vocab, 10).labels[0] == -1
    with pytest.raises(ValueError, match="binary"):
        vocabulary(rows)


def test_kl_numerics_and_masks():
    s = torch.tensor([math.log(3), -50.0, 50.0], requires_grad=True)
    t = torch.tensor([0.0, 100.0, -100.0], requires_grad=True)
    loss = bernoulli_kl(s, t, torch.tensor([True, False, False]))
    assert loss.item() == pytest.approx(0.5 * math.log(4 / 3))
    loss.backward()
    torch.testing.assert_close(s.grad, torch.tensor([0.25, 0.0, 0.0]))
    assert t.grad is None
    assert bernoulli_kl(s, t).isfinite()
    assert bernoulli_kl(s, t, torch.zeros(3, dtype=torch.bool)) == 0
    assert bernoulli_kl(t, t) == 0


def test_distillation_gradients():
    torch.manual_seed(8)
    x = torch.randn(5, 4, 16, requires_grad=True)
    h = torch.randn(5, 32, requires_grad=True)
    distill = Distillation(Config(width=16), 32)
    kd, align = distill(x, torch.randn(5), h)
    (kd + align).backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    assert h.grad is None
    assert all(p.grad is not None and p.grad.isfinite().all() for p in distill.parameters())
    ones = torch.ones(2, 4)
    assert alignment(ones, ones) == 0
    assert alignment(-ones, ones).item() == pytest.approx(2.5)


def test_teacher_cache_rejects_reordering_and_strips_heads(rows, model, tmp_path):
    teacher = Ranker(*model)
    path = tmp_path / "cache.pt"
    teacher.cache(rows, path)
    cache = load(path)
    logits, mean = teacher.infer(rows)
    torch.testing.assert_close(cache["logits"], logits)
    torch.testing.assert_close(cache["hidden"], mean)
    c = Config(width=8, depth=1)
    with pytest.raises(ValueError, match="differ"):
        train(rows[::-1], c, cache=cache)
    student, log = train(rows, c, epochs=2, batch_size=4, cache=cache)
    assert log[-1]["total"] == pytest.approx(
        log[-1]["bce"] + 0.5 * log[-1]["kl"] + 0.1 * log[-1]["alignment"]
    )
    ckpt = tmp_path / "model.pt"
    student.save(ckpt)
    payload = load(ckpt)
    assert set(payload) == {"version", "config", "vocab", "model"}
    restored = Ranker.load(ckpt)
    assert restored.predict(rows) == student.predict(rows)
    assert all(0 <= a["p"] <= 1 for r in restored.predict(rows) for a in r["ranking"])


def test_auc_ties():
    logits = torch.tensor([-1.0, 0.0, 0.0, 1.0])
    assert auc(logits, torch.tensor([0, 0, 1, 1])) == pytest.approx(0.875)
    assert auc(logits, torch.ones(4)) is None
    assert auc(logits, torch.zeros(4)) is None


def test_taobao_strict_time_split(tmp_path):
    convert = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/taobao.py"))[
        "convert"
    ]
    (tmp_path / "raw_sample.csv").write_text(
        "user,time_stamp,adgroup_id,pid,nonclk,clk\n"
        "u,20,b,s,1,0\nu,10,a,s,0,1\nu,10,b,z,0,1\nu,30,a,s,0,1\nu,20,a,s,0,1\n"
    )
    (tmp_path / "ad_feature.csv").write_text("adgroup_id,cate_id,brand\na,7,11.0\nb,8,\n")
    (tmp_path / "behavior_log.csv").write_text(
        "user,time_stamp,btag,cate,brand\nu,10,pv,8,1\nu,9,pv,7,11\nu,8,cart,7,11\n"
    )
    assert convert(tmp_path, tmp_path) == {"train": 2, "valid": 1, "test": 1}
    a, b = read(tmp_path / "train.jsonl")
    assert a["primary"] == b["primary"] == []
    assert [x["ts"] for x in a["auxiliary"]] == [9]
    assert a["candidates"][0]["brand"] == "11"
    v = read(tmp_path / "valid.jsonl")[0]
    assert len(v["primary"]) == len(v["auxiliary"]) == len(v["candidates"]) == 2
    assert len(read(tmp_path / "test.jsonl")[0]["primary"]) == 3


def test_cli(tmp_path, capsys):
    def run(*args):
        main([str(arg) for arg in args])
        return [json.loads(s) for s in capsys.readouterr().out.splitlines()]

    run("generate", "--out", tmp_path, "--train", 12, "--test", 3)
    args = ["--checkpoint", tmp_path / "model.pt"]
    data = ["--data", tmp_path / "train.jsonl"]
    run("train", *args, *data, "--epochs", 1, "--width", 16)
    run("cache", *args, *data, "--out", tmp_path / "teacher.pt")
    run(
        "train",
        *data,
        "--checkpoint",
        tmp_path / "student.pt",
        "--cache",
        tmp_path / "teacher.pt",
        "--width",
        8,
        "--depth",
        1,
        "--epochs",
        1,
        "--no-local-mix",
    )
    test = ["--data", tmp_path / "test.jsonl"]
    assert len(run("predict", *args, *test, "--chunk", 1)) == 3
    assert run("evaluate", *args, *test)[0]["requests"] == 3

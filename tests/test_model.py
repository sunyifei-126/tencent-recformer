import copy
import runpy
from pathlib import Path

import pytest
import torch

from recformer_rank.data import pack
from recformer_rank.layers import SparseExperts, mix_tokens
from recformer_rank.model import Config, RecFormer
from recformer_rank.pipeline import Ranker


def test_auto_split_backward_and_sparse_counts(rows, model):
    net, vocab = model
    batch = pack(rows, vocab, 32, True)
    out = net(batch)
    assert out.tokens.shape == (len(batch.owner), 4, 16)
    assert (out.counts.sum(-1) == 2 * len(batch.owner)).all()
    out.logits.square().mean().backward()
    assert net.fields.alpha.grad.abs().sum() > 0
    assert net.fields.enhance[0].weight.grad.abs().sum() == 0
    for module in (
        net.seq[0],
        net.pool[0],
        net.dase[0][0],
        net.tase[0].joint[0],
        net.decoders[0].raw[0],
    ):
        assert sum(p.grad.abs().sum() for p in module.parameters() if p.grad is not None) > 0
    assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
    with torch.no_grad():
        net.fields.alpha.fill_(0.5)
    net.zero_grad()
    net(batch).logits.sum().backward()
    assert net.fields.enhance[0].weight.grad.abs().sum() > 0


def test_mix_permutation_and_selection_only_bias():
    x = torch.arange(32).view(1, 4, 8)
    assert mix_tokens(x)[0, 0].tolist() == [0, 1, 8, 9, 16, 17, 24, 25]
    assert torch.equal(mix_tokens(mix_tokens(x)), x)
    layer = SparseExperts(4, 3, 1)
    z = torch.ones(5, 4)
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.bias[1] = 5
    y, counts = layer(z)
    assert counts.tolist() == [0, 5, 0]
    torch.testing.assert_close(y, layer.shared(z) + layer.routed[1](z) / 3)
    layer.balance(counts, 0.2)
    torch.testing.assert_close(layer.bias, torch.tensor([0.2, 4.8, 0.2]))
    torch.testing.assert_close(layer(z)[0], y)


def test_cache_chunking_candidate_order_and_padding(rows, model):
    net, vocab = model
    ranker = Ranker(net, vocab)
    x = copy.deepcopy(rows)
    x[0]["primary"] = []
    x[0]["auxiliary"] = []
    a, h = ranker.infer(x)
    b, k = ranker.infer(x, chunk=1, batch_size=1)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h, k, atol=1e-5, rtol=1e-5)
    c = x[0]["candidates"]
    for i, ad in enumerate(c):
        one = ranker.infer([{**x[0], "candidates": [ad]}])[0]
        torch.testing.assert_close(a[i], one[0], atol=1e-5, rtol=1e-5)
    c.reverse()
    d, _ = ranker.infer(x)
    torch.testing.assert_close(d[: len(c)], a[: len(c)].flip(0))
    torch.testing.assert_close(d[len(c) :], a[len(c) :])


def test_actual_dase_call_count(rows, model):
    check = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/check_reuse.py")
    )["check"]
    summary = check(Ranker(*model), rows[:2])
    assert summary["shared_dase_calls"] == 4
    assert summary["separate_dase_calls"] == summary["candidates"] * 4


def test_shared_graph_gradient_agrees_with_recomputation(rows, model):
    net, vocab = model
    row = rows[0]
    net(pack([row], vocab, 32)).logits.sum().backward()
    expected = net.tables[3].weight.grad.clone()
    net.zero_grad()
    for item in row["candidates"]:
        batch = pack([{**row, "candidates": [item]}], vocab, 32)
        net(batch).logits.sum().backward()
    torch.testing.assert_close(net.tables[3].weight.grad, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "dase,memory", [("window", "none"), ("none", "pool"), ("full", "target")]
)
def test_empty_histories_and_variants(dase, memory, rows, model):
    _, vocab = model
    c = Config(
        width=8,
        depth=1,
        dase=dase,
        memory=memory,
        auto_split=False,
        per_token=False,
        local_mix=False,
    )
    net = RecFormer(c, vocab)
    row = {**rows[0], "primary": [], "auxiliary": []}
    y = net(pack([row], vocab, 32))
    assert y.logits.isfinite().all()
    y.logits.sum().backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())


def test_inspect_memory(rows, model):
    inspect = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/inspect_memory.py")
    )["inspect"]
    row = rows[0]
    row["primary"] = []
    row["auxiliary"] = [{**row["candidates"][0], "ts": row["ts"] - i} for i in range(1, 8)]
    values = inspect(Ranker(*model), row)
    for candidate in values:
        assert candidate["primary"] == []
        assert [len(x["weights"]) for x in candidate["auxiliary"]] == [2, 4, 1]
        assert all(sum(x["weights"]) == pytest.approx(1) for x in candidate["auxiliary"])


def test_invalid_dimensions():
    for kw in (
        {"width": 14},
        {"heads": 1},
        {"history": 0},
        {"depth": 0},
        {"window": -1},
        {"experts": 1, "top_k": 2},
    ):
        with pytest.raises(ValueError):
            Config(**kw)

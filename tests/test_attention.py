import math

import pytest
import torch

from recformer_rank.attention import KV, Position, TokenLinear, attend, masked_softmax, rotate
from recformer_rank.layers import SegmentPool, TargetEncoder
from recformer_rank.model import Config


@pytest.mark.parametrize("window", [None, 0, 1, 3, 17])
def test_attention_against_explicit_loop_with_backward(window):
    torch.manual_seed(41)
    q, k, v = [
        torch.randn(3, 2, 6, 4, requires_grad=True, dtype=torch.float64) for _ in range(3)
    ]
    valid = torch.arange(6)[None, :] < torch.tensor([[6], [4], [0]])
    y = attend(q, KV(k, v, valid), window)
    expected = []
    for b in range(3):
        rows = []
        for i in range(6):
            indices = [
                j for j in range(6) if valid[b, j] and (window is None or i <= j <= i + window)
            ]
            if indices:
                p = ((q[b, :, i, None] * k[b, :, indices]).sum(-1) / 2).softmax(-1)
                rows.append((p[..., None] * v[b, :, indices]).sum(1).flatten())
            else:
                rows.append(torch.zeros(8, dtype=y.dtype))
        expected.append(torch.stack(rows))
    expected = torch.stack(expected)
    torch.testing.assert_close(y, expected)
    dx = torch.autograd.grad(y.square().sum(), (q, k, v))
    ref = torch.autograd.grad(expected.square().sum(), (q, k, v))
    for actual, target in zip(dx, ref, strict=True):
        torch.testing.assert_close(actual, target)
    assert (y[2] == 0).all()


def test_empty_softmax_and_gradient():
    x = torch.tensor([[1.0, -20.0], [3.0, 5.0]], requires_grad=True)
    p = masked_softmax(x, torch.tensor([[False, False], [True, False]]))
    assert p.tolist() == [[0, 0], [1, 0]]
    p.sum().backward()
    assert (x.grad == 0).all()


def test_rotary_relative_lag_at_large_timestamps():
    q = torch.tensor([1.0, 0.0], dtype=torch.float64).expand(1, 4, 1, 2)
    # Query uses request time and ordinal index zero. First time head uses seconds.
    now = 1800000000
    a = Position(torch.tensor([[0]]), torch.tensor([[now]]))
    b = Position(torch.tensor([[7]]), torch.tensor([[now - 1]]))
    sims = (rotate(q, a, "both") * rotate(q, b, "both")).sum(-1).flatten()
    torch.testing.assert_close(
        sims, torch.tensor([math.cos(7)] * 2 + [math.cos(1)] * 2, dtype=q.dtype)
    )
    assert torch.equal(rotate(q, b, "position")[:, 2:], q[:, 2:])
    assert torch.equal(rotate(q, b, "time")[:, :2], q[:, :2])
    assert torch.equal(rotate(q, b, "none"), q)


def test_per_token_linear_isolated_projections():
    layer = TokenLinear(4, 4)
    x = torch.randn(3, 4, 4)
    manual = torch.stack([x[:, i] @ layer.weight[i] for i in range(4)], dim=1)
    torch.testing.assert_close(layer(x), manual)


def test_segment_boundaries_target_and_inherited_clock():
    pool = SegmentPool(2)
    with torch.no_grad():
        pool.q.weight.copy_(torch.eye(2))
        pool.k.weight.copy_(torch.eye(2))
    tokens = torch.tensor(
        [
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 2.0],
                [3.0, 4.0],
                [10.0, 10.0],
                [10.0, 10.0],
                [10.0, 10.0],
            ]
        ]
    )
    pos = Position(torch.arange(7)[None], torch.tensor([[10, 8, 6, 3, 0, 0, 0]]))
    out, p = pool(
        torch.tensor([[1.0, 0.0], [0.0, 0.0]]),
        tokens,
        pool.k(tokens),
        pos,
        torch.tensor([0, 0]),
    )
    assert out.shape == (2, 3, 2)
    assert p.index.tolist() == [[0, 2, 6]] * 2 and p.time.tolist() == [[10, 6, 0]] * 2
    assert out[0, 0, 0] > out[1, 0, 0]
    torch.testing.assert_close(out[1], torch.tensor([[0.5, 0.5], [2.0, 3.0], [0.0, 0.0]]))


def test_cross_domain_single_softmax():
    # Zero queries and keys force a uniform distribution over three valid memories.
    c = Config(width=8, heads=2)
    block = TargetEncoder(c)
    with torch.no_grad():
        for param in block.parameters():
            param.zero_()
        for attn in block.joint:
            attn.value.weight.copy_(torch.eye(8))
            attn.output.weight.copy_(torch.eye(8))
    mem = [torch.ones(1, 1, 8), torch.full((1, 3, 8), 4.0)]
    pos = [
        Position(torch.zeros(1, 1, dtype=torch.long), torch.tensor([[5]])),
        Position(torch.arange(3)[None], torch.tensor([[4, 3, 0]])),
    ]
    out = block(mem, pos, torch.zeros(1, 4, 8))
    # Residual + sigmoid(0) * mean(1,4,4).
    torch.testing.assert_close(out[0], torch.full_like(out[0], 2.5))
    torch.testing.assert_close(out[1][:, :2], torch.full((1, 2, 8), 5.5))
    assert (out[1][:, 2] == 0).all()

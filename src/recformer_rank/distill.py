"""Training-only heads and losses from Appendix A."""

import torch
from torch import nn
from torch.nn import functional as F

from .layers import mlp


def bernoulli_kl(student, teacher, mask=None):
    """Eq. 16 reduced by valid count. Inputs are logits."""
    p = teacher.detach().double().sigmoid()
    s = student.double().sigmoid()
    a, b = p.clamp(1e-7, 1 - 1e-7), s.clamp(1e-7, 1 - 1e-7)
    term = p * (a.log() - b.log()) + (1 - p) * (torch.log1p(-a) - torch.log1p(-b))
    if mask is not None:
        term = term[mask]
    return (term.sum() / max(1, term.numel())).to(student.dtype)


def alignment(x, target):
    return (
        F.smooth_l1_loss(x, target) + 0.5 * (1 - F.cosine_similarity(x, target, dim=-1)).mean()
    )


class Distillation(nn.Module):
    def __init__(self, c, teacher_width):
        super().__init__()
        d = c.width
        self.tower = mlp(4 * d, d, 1)
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.layers = nn.ModuleList(
            nn.MultiheadAttention(d, c.heads, batch_first=True) for _ in range(2)
        )
        self.project = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, teacher_width)) for _ in range(2)
        )

    def forward(self, tokens, teacher_logits, teacher_mean):
        soft = bernoulli_kl(self.tower(tokens.flatten(1)).squeeze(-1), teacher_logits)
        q = self.query.expand(tokens.size(0), -1, -1)
        mean = tokens.mean(1)
        hidden = []
        for decoder, project in zip(self.layers, self.project, strict=True):
            q = q + decoder(q, tokens, tokens, need_weights=False)[0]
            hidden.append(alignment(project(q[:, 0] + mean), teacher_mean.detach()))
        return soft, 0.3 * hidden[0] + hidden[1]

"""Inverse dynamics model, after Garrido et al. 2026 (arXiv:2601.05230)"""

import torch
from einops import rearrange
from torch import nn

from h2r.models.module import CrossBlock


class IDM(nn.Module):
    """Latent action from two consecutive frames, regularized like a VAE"""

    def __init__(
        self,
        *,
        dim,
        z_dim=None,
        heads=4,
        dim_head=None,
        mlp_ratio=4,
    ):
        super().__init__()
        dim_head = dim_head or dim // heads
        z_dim = z_dim or dim

        self.pos_embedding = nn.Parameter(torch.randn(1, 2, dim))  # s_t, s_t+1: the readout needs their order
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.readout = CrossBlock(dim, heads, dim_head, mlp_ratio * dim)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 2 * z_dim)  # z_dim < dim: a bottleneck on top of the KL

        nn.init.zeros_(self.head.weight)  # start at the prior: z ~ N(0, 1), kl = 0
        nn.init.zeros_(self.head.bias)

    def forward(self, emb):
        """
        emb: (B, T, D) states
        returns z: (B, T-1, z_dim), kl: scalar
        """
        mu, logvar = self.posterior(emb)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if self.training else mu
        kl = 0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar).sum(-1).mean()
        return z, kl

    def posterior(self, emb):
        """mu, logvar of the latent action of each transition: (B, T-1, z_dim) each"""
        b = emb.size(0)
        x = torch.stack([emb[:, :-1], emb[:, 1:]], dim=2)  # pairs (t, t+1): (B, T-1, 2, D)
        x = rearrange(x, "b t n d -> (b t) n d") + self.pos_embedding
        query = self.query.expand(x.size(0), -1, -1)
        h = self.readout(query, x)[:, 0]  # the query reads s_t and s_t+1 directly

        mu, logvar = self.head(self.norm(h)).chunk(2, dim=-1)
        logvar = logvar.clamp(-10, 10)
        return tuple(rearrange(v, "(b t) d -> b t d", b=b) for v in (mu, logvar))

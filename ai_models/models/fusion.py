"""Fusion network (obs -> 256 -> 128, LayerNorm + GELU) with modality masking (plan 5.4).

Observation = concat(s_m [embed_dim], s_s [12 signal probs], s_n [5 news], s_p [8 private]).
The signals / news blocks can be replaced by a LEARNED mask token (+ a mask-flag input) with probability p during training, and
permanently when a block is disabled (ablations E1b, no-news twins). Zeros are a valid probability vector, so a token is used.
"""
from __future__ import annotations

import torch
from torch import nn

SIG, NEWS, PRIV = 12, 5, 8


class FusionMLP(nn.Module):
    def __init__(self, embed_dim: int, hidden: tuple[int, int] = (256, 128), sig_off: bool = False, news_off: bool = False):
        super().__init__()
        self.E, self.sig_off, self.news_off = embed_dim, sig_off, news_off
        self.obs_dim = embed_dim + SIG + NEWS + PRIV
        self.tok_sig = nn.Parameter(torch.zeros(SIG))
        self.tok_news = nn.Parameter(torch.zeros(NEWS))
        self.net = nn.Sequential(nn.Linear(self.obs_dim + 2, hidden[0]), nn.LayerNorm(hidden[0]), nn.GELU(),
                                 nn.Linear(hidden[0], hidden[1]), nn.LayerNorm(hidden[1]), nn.GELU())
        self.out_dim = hidden[1]

    def forward(self, obs: torch.Tensor, p_mask: float = 0.0) -> torch.Tensor:
        E = self.E
        m, s, n, p = obs[:, :E], obs[:, E:E + SIG], obs[:, E + SIG:E + SIG + NEWS], obs[:, E + SIG + NEWS:]
        B = obs.shape[0]
        ms = torch.full((B, 1), 1.0 if self.sig_off else 0.0, device=obs.device)
        mn = torch.full((B, 1), 1.0 if self.news_off else 0.0, device=obs.device)
        if p_mask > 0:
            ms = torch.maximum(ms, (torch.rand(B, 1, device=obs.device) < p_mask).float())
            mn = torch.maximum(mn, (torch.rand(B, 1, device=obs.device) < p_mask).float())
        s = torch.where(ms > 0, self.tok_sig.expand(B, -1), s)
        n = torch.where(mn > 0, self.tok_news.expand(B, -1), n)
        return self.net(torch.cat([m, s, n, p, ms, mn], dim=1))


def build_obs_np(market, signals, news, private):
    import numpy as np
    return np.concatenate([market, signals, news, private], axis=-1).astype(np.float32)

"""Market encoders over a window (B, L, F) of scaled Bybit 5-level book + trades features -> embedding (B, embed_dim) + 4 horizon heads.

kinds (PROJECT_PLAN 5.2):
  tcn         E1  IMM-lite: causal dilated TCN, no attention.
  tcn_mha     E3  TCN then MULTI-HEAD attention over the FEATURE axis (tokens = the F features, each embedded from its L-step
                  history), residual H' = attn(H_hat) + x, then FC. (IMM's FxF spatial attention replaced by MHA.)
  transformer E3b standard Transformer over time with mean pooling.
"""
from __future__ import annotations

import torch
from torch import nn

from ai_models.common import F, HORIZONS, N_CLASSES


class CausalConv1d(nn.Module):
    def __init__(self, cin, cout, k, dilation):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, k, dilation=dilation)

    def forward(self, x):
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class TCNBlock(nn.Module):
    def __init__(self, cin, cout, dilation, dropout):
        super().__init__()
        self.c1, self.c2 = CausalConv1d(cin, cout, 3, dilation), CausalConv1d(cout, cout, 3, dilation)
        self.act, self.drop = nn.GELU(), nn.Dropout(dropout)
        self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.drop(self.act(self.c1(x)))
        h = self.drop(self.act(self.c2(h)))
        return self.act(h + self.res(x))


class TCN(nn.Module):
    def __init__(self, cin, channels, layers, dropout):
        super().__init__()
        self.blocks = nn.Sequential(*[TCNBlock(cin if i == 0 else channels, channels, 2 ** i, dropout) for i in range(layers)])

    def forward(self, x):          # (B, C, L)
        return self.blocks(x)


class MarketEncoder(nn.Module):
    def __init__(self, kind: str = "tcn_mha", n_features: int = F, seq_len: int = 64, channels: int = 64, layers: int = 4,
                 d_model: int = 64, heads: int = 4, dropout: float = 0.1, embed_dim: int = 64):
        super().__init__()
        self.kind, self.n_features, self.seq_len, self.embed_dim = kind, n_features, seq_len, embed_dim
        if kind in ("tcn", "tcn_mha"):
            self.tcn = TCN(n_features, channels, layers, dropout)
        if kind == "tcn":
            self.out = nn.Sequential(nn.Linear(2 * channels, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim))
        elif kind == "tcn_mha":
            self.back = nn.Conv1d(channels, n_features, 1)                  # H_hat in R^{F x L}
            self.tok_h = nn.Linear(seq_len, d_model)
            self.tok_x = nn.Linear(seq_len, d_model)                        # embeds the raw history x (residual branch)
            self.feat_emb = nn.Parameter(torch.zeros(n_features, d_model))
            nn.init.normal_(self.feat_emb, std=0.02)
            self.mha = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
            self.norm = nn.LayerNorm(d_model)
            self.out = nn.Sequential(nn.Flatten(), nn.Linear(n_features * d_model, embed_dim), nn.GELU(), nn.LayerNorm(embed_dim))
        elif kind == "transformer":
            self.inp = nn.Linear(n_features, d_model)
            self.pos = nn.Parameter(torch.zeros(seq_len, d_model))
            nn.init.normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout, batch_first=True, norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, embed_dim), nn.LayerNorm(embed_dim))
        else:
            raise ValueError(f"unknown encoder kind {kind}")
        self.heads = nn.ModuleList([nn.Linear(embed_dim, N_CLASSES) for _ in HORIZONS])

    def embed(self, x: torch.Tensor) -> torch.Tensor:      # x: (B, L, F)
        if self.kind == "tcn":
            h = self.tcn(x.transpose(1, 2))
            return self.out(torch.cat([h[:, :, -1], h.mean(-1)], dim=1))
        if self.kind == "tcn_mha":
            xt = x.transpose(1, 2)                          # (B, F, L)
            h_hat = self.back(self.tcn(xt))
            q = self.tok_h(h_hat) + self.feat_emb
            a, _ = self.mha(q, q, q, need_weights=False)
            return self.out(self.norm(a + self.tok_x(xt)))   # H' = attn + x
        z = self.enc(self.inp(x) + self.pos[: x.shape[1]])
        return self.out(z.mean(1))

    def forward(self, x):
        e = self.embed(x)
        return e, torch.stack([h(e) for h in self.heads], dim=1)   # (B, E), (B, 4, 3)


def build_encoder(cfg_enc: dict) -> MarketEncoder:
    return MarketEncoder(cfg_enc["kind"], F, cfg_enc["seq_len"], cfg_enc["tcn_channels"], cfg_enc["tcn_layers"], cfg_enc["d_model"],
                         cfg_enc["heads"], cfg_enc["dropout"], cfg_enc["embed_dim"])

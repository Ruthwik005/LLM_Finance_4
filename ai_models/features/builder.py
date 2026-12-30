"""Vectorised L1 + trades feature builder (F = 25). Strictly causal: row t uses data with ts <= t only.

compute_features(df, warmup) takes ONE contiguous 500 ms segment (consecutive ts) and returns (X float32 (N,F), valid bool (N,)).
All rolling stats use cumulative sums (O(N), no Python loops in the hot path).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ai_models.common import FEATURE_NAMES

CONTEXT_ROWS = 1300   # history needed to continue features across files (max window is 1200)


def _rs(x: np.ndarray, w: int) -> np.ndarray:
    """Rolling sum over the last w rows (including t). Rows t < w-1 use the partial window."""
    c = np.cumsum(x, dtype=np.float64)
    out = c.copy()
    out[w:] = c[w:] - c[:-w]
    return out


def _lag(x: np.ndarray, k: int) -> np.ndarray:
    out = np.empty_like(x)
    out[:k] = x[0]
    out[k:] = x[:-k]
    return out


def compute_features(df: pd.DataFrame, warmup: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(df)
    mid = df["mid"].to_numpy(np.float64)
    spread_bp = df["spread"].to_numpy(np.float64) / mid * 1e4
    bq, aq = df["bid_qty"].to_numpy(np.float64), df["ask_qty"].to_numpy(np.float64)
    imb = (bq - aq) / np.maximum(bq + aq, 1e-12)
    micro_bp = (df["microprice"].to_numpy(np.float64) - mid) / mid * 1e4
    buy, sell = df["trade_buy_vol"].to_numpy(np.float64), df["trade_sell_vol"].to_numpy(np.float64)
    tvol = df["trade_vol"].to_numpy(np.float64)
    r1 = np.zeros(n)
    r1[1:] = (mid[1:] / mid[:-1] - 1.0) * 1e4
    f: dict[str, np.ndarray] = {"spread_bp": spread_bp}
    for k in (1, 5, 20, 120, 600, 1200):
        f[f"ret_{k}_bp"] = (mid / _lag(mid, k) - 1.0) * 1e4
    f["micro_minus_mid_bp"] = micro_bp
    f["imbalance"] = imb
    for w in (5, 20, 120):
        b, s = _rs(buy, w), _rs(sell, w)
        f[f"flow_imb_{w}"] = (b - s) / np.maximum(b + s, 1e-12)
        f[f"log_vol_{w}"] = np.log1p(_rs(tvol, w))
    for w in (20, 120, 600, 1200):
        m1, m2 = _rs(r1, w) / w, _rs(r1 * r1, w) / w
        f[f"rvol_{w}_bp"] = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
    frac = (df["ts_ms"].to_numpy(np.int64) % 86_400_000) / 86_400_000.0
    f["tod_sin"], f["tod_cos"] = np.sin(2 * np.pi * frac), np.cos(2 * np.pi * frac)
    f["log_quote_upd_20"] = np.log1p(_rs(df["n_quote_updates"].to_numpy(np.float64), 20))
    f["log_trade_n_20"] = np.log1p(_rs(df["trade_n"].to_numpy(np.float64), 20))
    f["last_minus_mid_bp"] = (df["last_px"].to_numpy(np.float64) - mid) / mid * 1e4
    f["spread_bp_mean_120"] = _rs(spread_bp, 120) / 120.0
    X = np.stack([f[name] for name in FEATURE_NAMES], axis=1).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    valid = np.arange(n) >= warmup
    return X, valid

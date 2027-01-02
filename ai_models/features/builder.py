"""Vectorised Bybit 5-level book + trades feature builder (F = len(FEATURE_NAMES)). Strictly causal: row t uses data with ts <= t only.

compute_features(df, warmup) takes ONE contiguous 500 ms segment (consecutive ts) and returns (X float32 (N,F), valid bool (N,)).
All rolling stats use cumulative sums (O(N), no Python loops in the hot path).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ai_models.common import FEATURE_NAMES

LEVEL_COLS = [f"{side}_{kind}{i}" for i in range(2, 6) for side in ("bid", "ask") for kind in ("px", "qty")]
DEPTH_COLS = LEVEL_COLS + [f"{side}_dep_{b}" for side in ("bid", "ask") for b in ("05bp", "1bp", "2bp", "5bp")] + ["ofi_l1", "ofi_l5"]

CONTEXT_ROWS = 1300   # history needed to continue features across files (max window is 1200)


def _rs(x: np.ndarray, w: int) -> np.ndarray:
    """Rolling sum over the last w rows (including t). Rows t < w-1 use the partial window."""
    bad = ~np.isfinite(x)
    if bad.any():                                      # one NaN would poison every later cumsum value
        warnings.warn(f"_rs: {int(bad.sum())} non-finite input value(s) set to 0 before the rolling cumsum", RuntimeWarning, stacklevel=2)
        x = np.where(bad, 0.0, x)
    c = np.cumsum(x, dtype=np.float64)
    out = c.copy()
    out[w:] = c[w:] - c[:-w]
    return out


def _lag(x: np.ndarray, k: int) -> np.ndarray:
    out = np.empty_like(x)
    out[:k] = x[0]
    out[k:] = x[:-k]
    return out


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a - b) / np.maximum(a + b, 1e-12)


def _depth_features(df: pd.DataFrame, mid: np.ndarray, bq1: np.ndarray, aq1: np.ndarray) -> dict[str, np.ndarray]:
    """The 20 Bybit depth features (levels 2-5, bp-band depth, OFI). Fails loudly when the replay lacks the columns (never zero-fills)."""
    miss = [c for c in DEPTH_COLS if c not in df.columns]
    if miss:
        raise KeyError(f"replay frame lacks depth columns {miss[:4]}... (regenerate replay with the Bybit converter / synthetic generator)")
    g = lambda c: df[c].to_numpy(np.float64)  # noqa: E731
    bp = {i: (g("bid_px") if i == 1 else g(f"bid_px{i}")) for i in range(1, 6)}
    ap = {i: (g("ask_px") if i == 1 else g(f"ask_px{i}")) for i in range(1, 6)}
    bq = {i: (bq1 if i == 1 else g(f"bid_qty{i}")) for i in range(1, 6)}
    aq = {i: (aq1 if i == 1 else g(f"ask_qty{i}")) for i in range(1, 6)}
    f: dict[str, np.ndarray] = {}
    for i in (2, 3, 4, 5):
        f[f"imb_l{i}"] = _ratio(bq[i], aq[i])
    for k in (3, 5):
        f[f"cum_imb_{k}"] = _ratio(sum(bq[i] for i in range(1, k + 1)), sum(aq[i] for i in range(1, k + 1)))
    tb, ta = sum(bq.values()), sum(aq.values())
    wmid = (sum(bp[i] * aq[i] for i in bp) + sum(ap[i] * bq[i] for i in ap)) / np.maximum(tb + ta, 1e-12)   # 5-level generalised microprice
    f["wmid_minus_mid_bp"] = (wmid - mid) / mid * 1e4

    def slope(px: dict, q: dict) -> np.ndarray:
        d = np.stack([np.abs(px[i] - mid) / mid * 1e4 for i in range(1, 6)], 1)
        y = np.log(np.maximum(np.cumsum(np.stack([q[i] for i in range(1, 6)], 1), axis=1), 1e-12))
        dc, yc = d - d.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
        var = (dc * dc).sum(1)
        sl = np.where(var > 1e-12, (dc * yc).sum(1) / np.maximum(var, 1e-12), 0.0)
        spacing = np.maximum(d[:, 4] - d[:, 0], 1e-6) / 4.0        # mean level spacing in bp (~ a few ticks): slope per LEVEL, not per bp
        return sl * spacing
    f["bid_slope"], f["ask_slope"] = slope(bp, bq), slope(ap, aq)
    for b in ("05bp", "1bp", "2bp", "5bp"):
        f[f"dep_imb_{b}"] = _ratio(g(f"bid_dep_{b}"), g(f"ask_dep_{b}"))
    d1 = _rs(bq1 + aq1, 120) / np.minimum(np.arange(len(mid)) + 1, 120)
    d5 = _rs(tb + ta, 120) / np.minimum(np.arange(len(mid)) + 1, 120)
    for w in (5, 20):
        f[f"ofi_l1_{w}"] = _rs(g("ofi_l1"), w) / np.maximum(d1, 1e-12)
        f[f"ofi_l5_{w}"] = _rs(g("ofi_l5"), w) / np.maximum(d5, 1e-12)
    f["bid_dist_l5_bp"] = (mid - bp[5]) / mid * 1e4
    f["ask_dist_l5_bp"] = (ap[5] - mid) / mid * 1e4
    f["log_dep_2bp_total"] = np.log1p(np.maximum(g("bid_dep_2bp") + g("ask_dep_2bp"), 0.0))
    return f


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
    f.update(_depth_features(df, mid, bq, aq))
    X = np.stack([f[name] for name in FEATURE_NAMES], axis=1).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    valid = np.arange(n) >= warmup
    return X, valid

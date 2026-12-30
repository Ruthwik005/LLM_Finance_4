"""Direction labels at several horizons with proper purging: rows whose [t, t+H] crosses a segment boundary, a data gap or the
end of the split are invalid (-1). Classes: 0 down, 1 flat, 2 up; tau_H = TRAIN quantile of |r| (about 1/3 flat)."""
from __future__ import annotations

import numpy as np


def forward_returns(mid: np.ndarray, seg: np.ndarray, gap: np.ndarray, horizons: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """returns r_bp (N,H) float32 (nan where invalid) and ok (N,H) bool."""
    n = len(mid)
    gcum = np.cumsum(gap.astype(np.int64))
    r = np.full((n, len(horizons)), np.nan, dtype=np.float32)
    ok = np.zeros((n, len(horizons)), dtype=bool)
    for j, h in enumerate(horizons):
        if h >= n:
            continue
        t = np.arange(n - h)
        good = (seg[t] == seg[t + h]) & (gcum[t + h] - gcum[t] == 0) & (~gap[t])
        r[t[good], j] = ((mid[t + h][good] / mid[t][good] - 1.0) * 1e4).astype(np.float32)
        ok[t, j] = good
    return r, ok


def fit_tau(r_bp: np.ndarray, ok: np.ndarray, usable: np.ndarray, flat_quantile: float) -> list[float]:
    taus = []
    for j in range(r_bp.shape[1]):
        m = ok[:, j] & usable
        taus.append(float(np.quantile(np.abs(r_bp[m, j]), flat_quantile)) if m.any() else 0.0)
    return taus


def to_classes(r_bp: np.ndarray, ok: np.ndarray, taus: list[float]) -> np.ndarray:
    y = np.full(r_bp.shape, -1, dtype=np.int8)
    for j, tau in enumerate(taus):
        r = r_bp[:, j]
        cls = np.where(r > tau, 2, np.where(r < -tau, 0, 1)).astype(np.int8)
        y[ok[:, j], j] = cls[ok[:, j]]
    return y

"""QuoteBuilder: decode a policy action in [-1,1]^4 into a 2+2-level quote in basis points of mid, and apply the risk layer.
The SAME code runs in the training env and in serving (PROJECT_PLAN 5.6: shared risk layer).

action = [center offset, full spread, bid L1 share, ask L1 share]
  offset_bp  = a0 * max_offset_bp                                  (in [-2, +2] bp)
  spread_bp  = s_min + (a1+1)/2 * (max_spread_bp - s_min)          (s_min = max(min_spread_bp, 1 tick), up to 10 bp)
  L1 share   = (a+1)/2 of the per-side volume goes to level 1, the rest to level 2 (level 2 is max(1 tick, level2_gap_bp) further)
Risk layer: |z| >= Z_thr = inv_threshold_frac * Zmax  ->  quote only the inventory-reducing side (size 0 on the other side).
"""
from __future__ import annotations

import numpy as np


def s_min_bp(mid: np.ndarray, env: dict, tick: float) -> np.ndarray:
    return np.maximum(env["min_spread_bp"], tick / mid * 1e4)


def decode(actions: np.ndarray, mid: np.ndarray, z: np.ndarray, env: dict, tick: float) -> dict:
    a = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0)
    mid = np.asarray(mid, dtype=np.float64)
    off = a[:, 0] * env["max_offset_bp"]
    smin = s_min_bp(mid, env, tick)
    spread = smin + (a[:, 1] + 1.0) / 2.0 * np.maximum(env["max_spread_bp"] - smin, 0.0)
    half = spread / 2.0
    gap = np.ceil(np.maximum(env["level2_gap_bp"], tick / mid * 1e4) * mid / 1e4 / tick) * tick
    bid1 = np.floor(mid * (1 + (off - half) / 1e4) / tick) * tick
    ask1 = np.ceil(mid * (1 + (off + half) / 1e4) / tick) * tick
    ask1 = np.maximum(ask1, bid1 + tick)
    zmax = env["max_inventory"]
    vol = env["volume_per_side_frac"] * zmax
    sb, sa = (a[:, 2] + 1.0) / 2.0, (a[:, 3] + 1.0) / 2.0
    zthr = env["inv_threshold_frac"] * zmax
    bid_on = (z < zthr).astype(np.float64)       # long beyond threshold: stop buying
    ask_on = (z > -zthr).astype(np.float64)
    return {"bid1": bid1, "bid2": bid1 - gap, "ask1": ask1, "ask2": ask1 + gap,
            "sb1": vol * sb * bid_on, "sb2": vol * (1 - sb) * bid_on, "sa1": vol * sa * ask_on, "sa2": vol * (1 - sa) * ask_on,
            "center_bp": off, "half_spread_bp": half, "bid_split": sb, "ask_split": sa,
            "bid_enabled": bid_on > 0, "ask_enabled": ask_on > 0}


def encode(center_bp, half_bp, bid_split, ask_split, mid, env: dict, tick: float) -> np.ndarray:
    """Inverse of decode (used to turn rule-expert quotes into actions). Inputs broadcastable arrays; returns (n,4)."""
    mid = np.asarray(mid, dtype=np.float64)
    smin = s_min_bp(mid, env, tick)
    a0 = np.clip(np.asarray(center_bp) / env["max_offset_bp"], -1, 1)
    a1 = np.clip(2 * (2 * np.asarray(half_bp) - smin) / np.maximum(env["max_spread_bp"] - smin, 1e-9) - 1, -1, 1)
    a2 = np.clip(2 * np.asarray(bid_split) - 1, -1, 1)
    a3 = np.clip(2 * np.asarray(ask_split) - 1, -1, 1)
    return np.stack(np.broadcast_arrays(a0, a1, a2, a3), axis=1).astype(np.float32)

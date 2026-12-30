"""Rule experts FOIC / LIIC / LTIIC (PROJECT_PLAN 5.7). They return actions in the policy action space (via QuoteBuilder.encode).

FOIC(d):   quote at the current best bid / best ask; one-sided beyond |z| > d (enforced by the env risk layer with Z_thr = d).
LTIIC:     ask = m + a + b*z + c*y_hat, bid = m - a + b*z + c*y_hat, y_hat in {-1,0,1} from the 1-minute signal (threshold 0.55).
LIIC:      LTIIC with c = 0 (inventory-only skew).
z is normalised inventory z/Zmax; a, b*z, c are in bp of mid. Beyond d only the inventory-reducing side is quoted (risk layer).
"""
from __future__ import annotations

import numpy as np

from ai_models.env.quote_builder import encode


def y_hat(p_up: np.ndarray, p_down: np.ndarray, thr: float) -> np.ndarray:
    return np.where(p_up > thr, 1.0, np.where(p_down > thr, -1.0, 0.0))


def _splits(zn: np.ndarray):
    """Favour (70% on level 1) the side that reduces inventory; 50/50 when flat."""
    ask_fav = np.where(zn > 0.05, 0.7, 0.5)
    bid_fav = np.where(zn < -0.05, 0.7, 0.5)
    return bid_fav, ask_fav


def ltiic_actions(raw: dict, params: dict, env_cfg: dict, tick: float, c_override: float | None = None) -> np.ndarray:
    a, b = params["a"], params["b"]
    c = params["c"] if c_override is None else c_override
    y = y_hat(raw["p_up_1m"], raw["p_down_1m"], params.get("signal_threshold", 0.55))
    zn = raw["z_norm"]
    center = b * zn + c * y
    bs, as_ = _splits(zn)
    return encode(center, np.full_like(zn, a), bs, as_, raw["mid"], env_cfg, tick)


def liic_actions(raw, params, env_cfg, tick):
    return ltiic_actions(raw, params, env_cfg, tick, c_override=0.0)


def foic_actions(raw: dict, params: dict, env_cfg: dict, tick: float) -> np.ndarray:
    mid = raw["mid"]
    half = (raw["ask"] - raw["bid"]) / mid * 1e4 / 2.0
    center = ((raw["ask"] + raw["bid"]) / 2.0 - mid) / mid * 1e4
    zn = raw["z_norm"]
    bs, as_ = _splits(zn)
    return encode(center, half, bs, as_, mid, env_cfg, tick)


EXPERTS = {"foic": foic_actions, "liic": liic_actions, "ltiic": ltiic_actions}

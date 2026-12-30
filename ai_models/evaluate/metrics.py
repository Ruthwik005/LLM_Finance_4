"""Rollout recorder and market-making metrics (EPnL, MAP, RPT, PnLMAP, Sharpe, drawdown, fill rate, half-life, adverse selection,
dealer mark-outs and P&L attribution). Definitions follow PROJECT_PLAN 5.5 / 14."""
from __future__ import annotations

import numpy as np

from ai_models.env.mm_env import VecMMEnv

MARKOUT_STEPS = {"10s": 20, "1m": 120, "5m": 600}


def rollout(env: VecMMEnv, act_fn, starts: np.ndarray) -> dict:
    env.auto_reset = False
    obs = env.reset(starts)
    T, n = env.T, env.n
    keys = ["equity", "z", "buy_q", "sell_q", "buy_px", "sell_px", "mid", "row", "bid1", "ask1", "mkt_spread_bp", "spread_capture", "fee", "reward"]
    rec = {k: np.zeros((T, n)) for k in keys}
    for t in range(T):
        nobs, r, done, info = env.step(act_fn(obs))
        for k, v in (("equity", "equity"), ("z", "z"), ("buy_q", "fill_buy_qty"), ("sell_q", "fill_sell_qty"), ("buy_px", "fill_buy_px"),
                     ("sell_px", "fill_sell_px"), ("mid", "mid"), ("row", "row"), ("bid1", "quote_bid1"), ("ask1", "quote_ask1"),
                     ("mkt_spread_bp", "market_spread_bp"), ("spread_capture", "spread_capture"), ("fee", "fee")):
            rec[k][t] = info[v]
        rec["reward"][t] = r
        obs = nobs
    rec["starts"] = np.asarray(starts)
    return rec


def _ar1_half_life(z: np.ndarray) -> float:
    x, y = z[:-1].ravel(), z[1:].ravel()
    den = float((x * x).sum())
    if den < 1e-12:
        return float("nan")
    phi = float((x * y).sum() / den)
    return float(np.log(2) / -np.log(phi)) if 0 < phi < 1 else float("inf") if phi >= 1 else 0.0


def episode_metrics(rec: dict, data, tick: float, n_ref: float) -> dict:
    eq, z = rec["equity"], rec["z"]
    epnl = eq[-1]                                                    # VUSD per episode
    absz = np.abs(z)
    map_ = absz.sum(0) / np.maximum((absz > 1e-9).sum(0), 1)
    sell_val, sell_q = np.nansum(np.nan_to_num(rec["sell_px"]) * rec["sell_q"], 0), rec["sell_q"].sum(0)
    buy_val, buy_q = np.nansum(np.nan_to_num(rec["buy_px"]) * rec["buy_q"], 0), rec["buy_q"].sum(0)
    ok = (sell_q > 0) & (buy_q > 0)
    mkt_spread_abs = (rec["mkt_spread_bp"] / 1e4 * rec["mid"]).mean(0)
    rpt = np.where(ok, (sell_val / np.maximum(sell_q, 1e-12) - buy_val / np.maximum(buy_q, 1e-12)) / np.maximum(mkt_spread_abs, 1e-12), np.nan)
    pnlmap = np.where(map_ > 1e-9, epnl / np.maximum(map_, 1e-9), np.nan)
    peak = np.maximum.accumulate(np.vstack([np.zeros((1, eq.shape[1])), eq]), axis=0)[1:]
    mdd = (peak - eq).max(0)
    fills = (rec["buy_q"] + rec["sell_q"]) > 0
    qchg = (np.diff(rec["bid1"], axis=0) != 0) | (np.diff(rec["ask1"], axis=0) != 0)
    # daily Sharpe over test days (no annualisation): episodes grouped by the day of their start row
    days = data.day_idx[rec["starts"]]
    dsum = np.array([epnl[days == d].sum() for d in np.unique(days)])
    dmean = np.array([epnl[days == d].mean() for d in np.unique(days)])
    sharpe = float(dmean.mean() / dmean.std()) if len(dmean) > 1 and dmean.std() > 1e-12 else float("nan")
    # adverse selection + mark-outs (per unit, bp of fill price; positive = good for the dealer)
    rows = rec["row"].astype(np.int64)
    N = len(data.mid)
    out_mo, adv = {}, []
    for side, q, px in (("sell", rec["sell_q"], rec["sell_px"]), ("buy", rec["buy_q"], rec["buy_px"])):
        m = q > 0
        r_, q_, p_ = rows[m], q[m], px[m]
        sgn = 1.0 if side == "sell" else -1.0                      # dealer sold -> gains if mid later is LOWER than fill price
        for name, h in MARKOUT_STEPS.items():
            idx = np.minimum(r_ + h, N - 1)
            mo = sgn * (p_ - data.mid[idx]) / p_ * 1e4
            out_mo.setdefault(name, []).append((mo * q_, q_))
        win = data.mid[np.minimum(r_[:, None] + np.arange(1, 11), N - 1)]
        adv.append((win.min(1) <= p_ - tick) if side == "buy" else (win.max(1) >= p_ + tick))
    mo = {k: float(sum(x[0].sum() for x in v) / max(1e-12, sum(x[1].sum() for x in v))) for k, v in out_mo.items()}
    adv_ratio = float(np.concatenate(adv).mean()) if sum(len(a) for a in adv) else float("nan")
    spread_cap = rec["spread_capture"].sum(0)
    fee = rec["fee"].sum(0)
    return {"episodes": int(eq.shape[1]), "EPnL_mean": float(epnl.mean()), "EPnL_std": float(epnl.std()),
            "EPnL_bp_Nref": float(1e4 * epnl.mean() / n_ref), "MAP": float(map_.mean()), "RPT": float(np.nanmean(rpt)) if ok.any() else float("nan"),
            "PnLMAP": float(np.nanmean(pnlmap)), "Sharpe_daily": sharpe, "max_drawdown": float(mdd.mean()),
            "fill_rate": float(fills.mean()), "inventory_half_life_steps": _ar1_half_life(z), "quote_update_rate": float(qchg.mean()),
            "adverse_selection_ratio": adv_ratio, "markout_bp": mo, "attribution": {"spread_captured": float(spread_cap.mean()),
            "inventory_effect": float((epnl - spread_cap + fee).mean()), "fees": float(-fee.mean())},
            "abs_inventory_frac": float(absz.mean() / 1.0), "epnl_per_episode": epnl.tolist()}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> dict:
    """Paired bootstrap of mean(a - b) over episodes (use days when >= 5 test days are available)."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return {"mean_diff": float(d.mean()), "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]}

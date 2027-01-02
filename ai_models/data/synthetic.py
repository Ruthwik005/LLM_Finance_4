"""SYNTHETIC replay generator for smoke runs and demos. NOT REAL MARKET DATA.

Hidden slow alpha + herding flow + mean-reverting microstructure noise + volatility clusters (see gen_day) make signals and
short-horizon reversion learnable, so a correct pipeline can show learning. Never present results from this data as market evidence.

    python -m ai_models.data.synthetic --out ai_models/storage/replay_synthetic --symbol BTCUSDT --start 2023-06-01 --end 2023-06-12 --hours 3
Use `--out artifacts/replay` to feed the backend demo store (it writes MANIFEST.json with synthetic=true).
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from ai_models.common import DEPTH_BANDS_BP, N_LEVELS, STEP_MS, STORAGE
from ai_models.data.replay import date_range, day_start_ms, finalize_replay_frame, write_day


def _cont_ofi(px: np.ndarray, qty: np.ndarray, bid: bool) -> np.ndarray:
    """Cont et al. per-level OFI between consecutive steps (0 on the first step)."""
    po, qo, pn, qn = px[:-1], qty[:-1], px[1:], qty[1:]
    e = (np.where(pn >= po, qn, 0.0) - np.where(pn <= po, qo, 0.0)) if bid else (np.where(pn >= po, qo, 0.0) - np.where(pn <= po, qn, 0.0))
    return np.r_[0.0, e]


def _synth_depth(rng, bid, ask, bq1, aq1, tick, logimb) -> dict:
    """SYNTHETIC levels 2..5 (tick-spaced with random gaps, thicker away from the touch), cumulative depth bands (levels 1-5 then the
    level-5 size repeated per tick beyond it) and Cont OFI from the synthetic levels. Not real depth."""
    n = len(bid)
    out: dict = {}
    px = {"bid": [bid], "ask": [ask]}
    qt = {"bid": [bq1], "ask": [aq1]}
    for k in range(1, N_LEVELS):
        step = tick * (1 + rng.poisson(0.6, n))
        px["bid"].append(px["bid"][-1] - step)
        px["ask"].append(px["ask"][-1] + step)
        grow = 1.0 + 0.25 * k
        sign = 0.5 * logimb
        qt["bid"].append(np.round(bq1 * grow * np.exp(0.35 * rng.standard_normal(n) + 0.3 * sign), 3))
        qt["ask"].append(np.round(aq1 * grow * np.exp(0.35 * rng.standard_normal(n) - 0.3 * sign), 3))
    for sd in ("bid", "ask"):
        for k in range(2, N_LEVELS + 1):
            out[f"{sd}_px{k}"] = px[sd][k - 1]
            out[f"{sd}_qty{k}"] = qt[sd][k - 1]
    mid = (bid + ask) / 2.0
    for sd in ("bid", "ask"):
        dist = [np.abs(px[sd][k] - mid) / mid * 1e4 for k in range(N_LEVELS)]
        for x, name in zip(DEPTH_BANDS_BP, ("05bp", "1bp", "2bp", "5bp")):
            tot = sum(np.where(dist[k] <= x, qt[sd][k], 0.0) for k in range(N_LEVELS))
            extra = np.maximum(np.floor((x - dist[-1]) * mid / 1e4 / tick), 0.0)        # unseen levels beyond level 5
            out[f"{sd}_dep_{name}"] = tot + extra * qt[sd][-1] * (dist[-1] <= x)
    ob = [_cont_ofi(px["bid"][k], qt["bid"][k], True) + _cont_ofi(px["ask"][k], qt["ask"][k], False) for k in range(N_LEVELS)]
    out["ofi_l1"] = ob[0]
    out["ofi_l5"] = sum(ob)
    return out


def gen_day(d: str, start_price: float, hours: float, tick: float, seed: int) -> tuple[pd.DataFrame, float]:
    """One SYNTHETIC day with a learnable but honest structure (all constants in bp per 500 ms step):
      * stochastic-volatility clusters:       sigma_t = 0.35 * exp(0.35 * lv_t), lv slow AR(1)
      * slow hidden alpha (tau ~ 200 steps):  drift = 0.02 * alpha_t  (about 2.4 bp per minute at |alpha| = 1, noise per minute 3.8 bp)
      * informed + herding order flow:        buy share = sigmoid(1.2 alpha + 0.8 herd), herd is an AR(1) (phi = 0.95)
      * permanent price impact of signed flow (0.04 bp per unit)  -> sells coincide with price drops (adverse selection for passive quotes)
      * mean-reverting microstructure noise:  mid = p* (1 + u), u AR(1) with phi = 0.7, std 0.45 bp (bid-ask bounce / temporary impact)
      * book imbalance carries alpha and -u (bid-heavy when the mid is below fair value)
      * trade prints are path-aware (range of the touch over the bucket + a few ticks) so a quote is only hit when the market traded through it
    A correct pipeline can exploit (i) the signal heads, (ii) the short-horizon bounce, (iii) inventory risk; none of this is real market data."""
    rng = np.random.default_rng((seed * 1_000_003 + zlib.crc32(d.encode())) % (2**32))
    n = int(hours * 3600 * 1000 / STEP_MS)
    alpha = lfilter([1.0], [1.0, -0.995], rng.standard_normal(n)) * np.sqrt(1 - 0.995**2)
    lv = lfilter([1.0], [1.0, -0.999], rng.standard_normal(n)) * 0.045
    vol = np.exp(0.35 * lv)
    herd = lfilter([1.0], [1.0, -0.95], rng.standard_normal(n)) * np.sqrt(1 - 0.95**2)
    p_buy = 1 / (1 + np.exp(-(1.2 * alpha + 0.8 * herd)))
    lam = 2.5 * vol * np.exp(0.2 * rng.standard_normal(n))
    cnt = rng.poisson(lam)
    buys = rng.binomial(cnt, p_buy)
    sells = cnt - buys
    qflow = (buys - sells) / np.sqrt(np.maximum(lam, 0.5))
    r_eff = 0.02 * alpha + 0.04 * qflow + 0.35 * vol * rng.standard_normal(n)       # efficient-price return, bp / step
    pstar = start_price * np.exp(np.cumsum(r_eff) / 1e4)
    u_sd = 0.45
    u = lfilter([1.0], [1.0, -0.7], rng.standard_normal(n)) * np.sqrt(1 - 0.7**2) * u_sd
    mid = pstar * (1.0 + u / 1e4)
    spread_ticks = 1 + rng.poisson(0.08 * vol**2, n)
    bid = np.floor((mid - 0.5 * spread_ticks * tick) / tick) * tick
    ask = bid + spread_ticks * tick
    logimb = 0.5 * alpha - 0.4 * (u / u_sd) + 0.5 * rng.standard_normal(n)
    base = np.exp(0.6 * rng.standard_normal(n))
    bid_qty = np.round(2.0 * base * np.exp(0.5 * logimb), 3)
    ask_qty = np.round(2.0 * base * np.exp(-0.5 * logimb), 3)
    lvl = _synth_depth(rng, bid, ask, bid_qty, ask_qty, tick, logimb)
    mean_sz = 0.15
    buy_vol = np.where(buys > 0, rng.gamma(np.maximum(buys, 1) * 1.0, mean_sz), 0.0)
    sell_vol = np.where(sells > 0, rng.gamma(np.maximum(sells, 1) * 1.0, mean_sz), 0.0)
    extra_b = np.floor(rng.exponential(0.5 * vol * (1 + buy_vol), n))
    extra_s = np.floor(rng.exponential(0.5 * vol * (1 + sell_vol), n))
    ask_prev = np.r_[ask[0], ask[:-1]]
    bid_prev = np.r_[bid[0], bid[:-1]]
    tmax = np.where(buys > 0, np.maximum(ask, ask_prev) + extra_b * tick, np.nan)     # path-aware: also the previous touch
    tmin = np.where(sells > 0, np.minimum(bid, bid_prev) - extra_s * tick, np.nan)
    tot = buy_vol + sell_vol
    vw = np.where(tot > 0, (np.nan_to_num(tmax) * buy_vol + np.nan_to_num(tmin) * sell_vol) / np.where(tot > 0, tot, 1), np.nan)
    last_buy = rng.random(n) < np.where(cnt > 0, buys / np.maximum(cnt, 1), 0.5)
    last_px = np.where(cnt > 0, np.where(last_buy & (buys > 0) | (sells == 0), np.nan_to_num(tmax, nan=0), np.nan_to_num(tmin, nan=0)), np.nan)
    last_px = np.where(last_px == 0, np.nan, last_px)
    t0 = day_start_ms(d)
    ts = t0 + STEP_MS * np.arange(1, n + 1, dtype=np.int64)
    df = pd.DataFrame({
        "ts_ms": ts, "bid_px": bid, "bid_qty": bid_qty, "ask_px": ask, "ask_qty": ask_qty,
        "n_quote_updates": np.clip(rng.poisson(9 * vol), 1, 30), "trade_n": cnt,
        "trade_vol": tot, "trade_buy_vol": buy_vol, "trade_sell_vol": sell_vol,
        "last_px": last_px, "vwap": vw, "stale_ms": np.zeros(n, dtype=np.int32),
        "gap_flag": np.zeros(n, dtype=bool), "trade_min_px": tmin, "trade_max_px": tmax,
        **lvl,
    })
    return finalize_replay_frame(df), float(pstar[-1])


def generate(out_dir: Path, symbol: str, start: str, end: str, hours: float, base_price: float, tick: float, seed: int) -> list[Path]:
    out_dir = Path(out_dir)
    paths, price = [], base_price
    for d in date_range(start, end):
        df, price = gen_day(d, price, hours, tick, seed)
        paths.append(write_day(df, out_dir, symbol, d, {"synthetic": True, "venue": "synthetic", "levels": N_LEVELS, "generator": "ai_models.data.synthetic", "seed": seed}))
    man = out_dir / symbol / "MANIFEST.json"
    man.write_text(json.dumps({"synthetic": True, "WARNING": "SYNTHETIC DATA - not a real market", "symbol": symbol, "start": start,
                               "end": end, "levels": N_LEVELS, "hours_per_day": hours, "seed": seed, "tick": tick}, indent=2))
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(STORAGE / "replay_synthetic"))
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--start", default="2023-06-01")
    ap.add_argument("--end", default="2023-06-12")
    ap.add_argument("--hours", type=float, default=3.0, help="hours of each day to generate (24 = full day)")
    ap.add_argument("--base-price", type=float, default=27000.0)
    ap.add_argument("--tick", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ps = generate(Path(a.out), a.symbol, a.start, a.end, a.hours, a.base_price, a.tick, a.seed)
    print(f"[SYNTHETIC] wrote {len(ps)} day files to {a.out}/{a.symbol}")


if __name__ == "__main__":
    main()

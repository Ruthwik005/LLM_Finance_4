"""Build features + labels + train-only scaler for the train/val/test splits (memory-mapped .npy output).

    python -m ai_models.features.build_features --config fast_smoke.yaml

Output (<run>/features/): features.json, scaler.json, <split>/X_raw.npy, X.npy (scaled), labels.npy (N,4 int8, -1 invalid),
meta.npz (ts_ms, seg, gap, valid, day_idx), arrays/<name>.npy (market arrays used by the env).
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ai_models.common import (F, FEATURE_NAMES, HORIZONS, STEP_MS, add_common_args, config_from_args, feature_hash, run_dir,
                              stable_hash, storage_path, write_json)
from ai_models.data.replay import date_range, is_synthetic_dir
from ai_models.features.builder import CONTEXT_ROWS, DEPTH_COLS, compute_features
from ai_models.features.labels import fit_tau, forward_returns, to_classes
from ai_models.features.splits import make_splits

MARKET_COLS = ["mid", "bid_px", "ask_px", "bid_qty", "ask_qty", "trade_min_px", "trade_max_px", "trade_buy_vol", "trade_sell_vol", "last_px"]
NEED_COLS = ["ts_ms", "mid", "spread", "microprice", "bid_qty", "ask_qty", "bid_px", "ask_px", "trade_buy_vol", "trade_sell_vol",
             "trade_vol", "trade_n", "n_quote_updates", "last_px", "gap_flag", "trade_min_px", "trade_max_px"] + DEPTH_COLS
# level-2..5 prices/sizes and the 5 bp depth band are also kept as market arrays (used by the optional queue_aware fill heuristic)
ENV_DEPTH_ARRAYS = [c for c in DEPTH_COLS if c[:3] in ("bid", "ask") and "dep_" not in c] + ["bid_dep_5bp", "ask_dep_5bp"]


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, cwd=Path(__file__).parent).decode().strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _carry_tail(df: pd.DataFrame) -> pd.DataFrame | None:
    """History to continue rolling features into the next day: the last CONTEXT_ROWS rows, but never spanning a gap_flag break."""
    tail = df.iloc[-CONTEXT_ROWS:]
    g = np.flatnonzero(tail.gap_flag.to_numpy())
    if len(g):
        tail = tail.iloc[g[-1] + 1:]
    return tail if len(tail) else None


def build_split(cfg: dict, dates: list[str], out: Path, rdir: Path, sym: str, day_offset: int, all_dates: list[str]) -> dict:
    """Streams day files (with CONTEXT_ROWS carry-over so rolling windows continue across midnight)."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "arrays").mkdir(exist_ok=True)
    warm = cfg["features"]["warmup_steps"]
    first = all_dates.index(dates[0])
    ctx_dates = all_dates[max(0, first - 1):first]          # previous day (gap day) supplies warm-up context if it exists
    rows = [pq.ParquetFile(rdir / sym / f"{d}.parquet").metadata.num_rows for d in dates]
    n = int(sum(rows))
    Xr = np.lib.format.open_memmap(out / "X_raw.npy", mode="w+", dtype=np.float32, shape=(n, F))
    arrs = {k: np.lib.format.open_memmap(out / "arrays" / f"{k}.npy", mode="w+", dtype=np.float64, shape=(n,)) for k in MARKET_COLS + ENV_DEPTH_ARRAYS}
    ts_all = np.empty(n, np.int64); gap_all = np.zeros(n, bool); valid_all = np.zeros(n, bool)
    seg_all = np.zeros(n, np.int32); day_all = np.zeros(n, np.int16)
    carry, seg_id, seg_rows = None, 0, 0
    for d in ctx_dates:                                     # prime carry from the day before the split (history only)
        p = rdir / sym / f"{d}.parquet"
        if p.exists():
            carry = _carry_tail(pd.read_parquet(p, columns=NEED_COLS))
            seg_rows = 0 if carry is None else len(carry)
    pos = 0
    for di, d in enumerate(dates):
        df = pd.read_parquet(rdir / sym / f"{d}.parquet", columns=NEED_COLS)
        if carry is not None and len(carry) and df.ts_ms.iloc[0] - carry.ts_ms.iloc[-1] == STEP_MS:
            ctx = carry
            seg_rows = len(carry)
        else:
            ctx = None
            if carry is not None or di > 0 or pos > 0:
                seg_id += 1
            seg_rows = 0
        # a contiguous day may itself contain irregular steps: split into segments
        brk = np.flatnonzero(np.diff(df.ts_ms.to_numpy()) != STEP_MS) + 1
        edges = [0, *brk.tolist(), len(df)]
        for si in range(len(edges) - 1):
            part = df.iloc[edges[si]:edges[si + 1]]
            if si > 0:
                seg_id += 1; ctx = None; seg_rows = 0
            full = pd.concat([ctx, part]) if ctx is not None else part
            X, _ = compute_features(full, warm)
            X = X[len(full) - len(part):]
            m = len(part)
            idx = seg_rows + np.arange(m)
            sl = slice(pos, pos + m)
            Xr[sl] = X
            valid_all[sl] = idx >= warm
            seg_all[sl] = seg_id
            for k in MARKET_COLS + ENV_DEPTH_ARRAYS:
                arrs[k][sl] = part[k].to_numpy(np.float64)
            ts_all[sl] = part.ts_ms.to_numpy(); gap_all[sl] = part.gap_flag.to_numpy(); day_all[sl] = day_offset + di
            pos += m; seg_rows += m
        carry = _carry_tail(df)
    Xr.flush()
    for a in arrs.values():
        a.flush()
    np.savez(out / "meta.npz", ts_ms=ts_all, seg=seg_all, gap=gap_all, valid=valid_all, day_idx=day_all)
    return {"n": n}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    a = ap.parse_args()
    cfg = config_from_args(a)
    d = cfg["data"]
    rdir, sym = storage_path(d["replay_dir"]), d["symbol"]
    all_dates = date_range(d["start"], d["end"])
    if not any((rdir / sym / f"{x}.parquet").exists() for x in all_dates):
        raise SystemExit(f"no replay data in {rdir}/{sym}. Run: python -m ai_models.data.synthetic (smoke) or download_bybit + convert_bybit")
    sp = cfg["splits"]
    splits = make_splits(all_dates, sp["train_days"], sp["val_days"], sp["test_days"], sp["gap_days"])
    missing = [x for dates in splits.values() for x in dates if not (rdir / sym / f"{x}.parquet").exists()]
    if missing:
        raise SystemExit(f"configured split day file(s) missing in {rdir}/{sym}: {missing} (refusing to shift the splits silently)")
    fdir = run_dir(cfg, "features")
    info = {}
    for name, dates in splits.items():
        info[name] = build_split(cfg, dates, fdir / name, rdir, sym, all_dates.index(dates[0]), all_dates)
        print(f"{name}: {len(dates)} days ({dates[0]}..{dates[-1]}), rows={info[name]['n']}")
    # ---- train-only scaler
    Xtr = np.load(fdir / "train" / "X_raw.npy", mmap_mode="r")
    mtr = np.load(fdir / "train" / "meta.npz")
    sel = np.flatnonzero(mtr["valid"])[::5]
    sample = np.asarray(Xtr[sel], dtype=np.float64)
    mean, std = sample.mean(0), sample.std(0)
    std = np.where(std < 1e-8, 1.0, std)
    scaler = {"mean": mean.tolist(), "std": std.tolist(), "fit_split": "train", "clip": cfg["features"]["clip"],
              "n_fit_rows": int(len(sel)), "feature_names": FEATURE_NAMES, "feature_hash": feature_hash()}
    scaler["hash"] = stable_hash({"mean": scaler["mean"], "std": scaler["std"]})
    write_json(fdir / "scaler.json", scaler)
    clip = float(cfg["features"]["clip"])
    # ---- scale + labels
    horizons = HORIZONS
    taus = None
    for name in ("train", "val", "test"):
        sd = fdir / name
        Xr = np.load(sd / "X_raw.npy", mmap_mode="r")
        Xs = np.lib.format.open_memmap(sd / "X.npy", mode="w+", dtype=np.float32, shape=Xr.shape)
        for i in range(0, len(Xr), 500_000):
            Xs[i:i + 500_000] = np.clip((np.asarray(Xr[i:i + 500_000], np.float64) - mean) / std, -clip, clip)
        Xs.flush()
        m = np.load(sd / "meta.npz")
        mid = np.load(sd / "arrays" / "mid.npy", mmap_mode="r")
        r, ok = forward_returns(np.asarray(mid), m["seg"], m["gap"], horizons)
        if name == "train":
            taus = fit_tau(r, ok, m["valid"], cfg["labels"]["flat_quantile"])
        y = to_classes(r, ok, taus)
        np.save(sd / "labels.npy", y)
        frac = [(float(((y[:, j] == 1)[m["valid"]]).sum() / max(1, ((y[:, j] >= 0)[m["valid"]]).sum()))) for j in range(len(horizons))]
        print(f"  {name}: label-valid share {[round(float((y[:, j] >= 0).mean()), 3) for j in range(len(horizons))]}, flat share {[round(x, 3) for x in frac]}")
    meta = {"feature_names": FEATURE_NAMES, "feature_hash": feature_hash(), "horizons": horizons, "taus_bp": taus,
            "splits": splits, "rows": {k: v["n"] for k, v in info.items()}, "scaler_hash": scaler["hash"],
            "symbol": sym, "instrument": d["instrument"], "tick_size": d["tick_size"], "synthetic": is_synthetic_dir(rdir, sym),
            "warmup_steps": cfg["features"]["warmup_steps"], "git_sha": _git_sha(),
            "config_hash": stable_hash({k: cfg[k] for k in ("data", "splits", "features", "labels")})}
    write_json(fdir / "features.json", meta)
    print("features ->", fdir, "| taus (bp):", [round(t, 3) for t in taus])


if __name__ == "__main__":
    main()

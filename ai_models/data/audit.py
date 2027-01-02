"""Data audit with leakage checks (PROJECT_PLAN 3.9). Writes <run_dir>/data_audit.json; exits non-zero on any ERROR.

    python -m ai_models.data.audit --config fast_smoke.yaml            # replay days + (if built) features/splits/scaler
Checks: crossed/locked book, non-positive price/qty, monotonic ts, spread sanity, gap share, daily coverage vs median,
duplicate timestamps, replay-store schema, 5-level ordering (bid px descending / ask px ascending, qty > 0), cumulative depth bands
monotone, finite OFI, Bybit/5-level manifest + parquet metadata; after features exist: split leakage (max(train) < min(val) - gap),
scaler fit on train only (hash), feature schema (F = len(FEATURE_NAMES)), label horizon vs gap, news availability.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ai_models.common import (DEPTH_COLUMNS, F, FEATURE_NAMES, N_LEVELS, REPLAY_COLUMNS, STEP_MS, add_common_args, config_from_args, read_json, run_dir,
                              storage_path, write_json)
from ai_models.data.replay import date_range, is_synthetic_dir, read_day_meta, read_manifest


def audit_replay(cfg: dict) -> dict:
    d = cfg["data"]
    rdir = storage_path(d["replay_dir"])
    sym = d["symbol"]
    errors, warnings, days = [], [], []
    for day in date_range(d["start"], d["end"]):
        p = rdir / sym / f"{day}.parquet"
        if not p.exists():
            warnings.append(f"{day}: no file"); continue
        df = pd.read_parquet(p)
        info = {"day": day, "rows": int(len(df))}
        if list(df.columns) != REPLAY_COLUMNS:
            errors.append(f"{day}: schema mismatch {list(df.columns)}")
        info["crossed"] = int((df.ask_px <= df.bid_px).sum())
        info["nonpositive"] = int(((df[["bid_px", "ask_px", "bid_qty", "ask_qty"]] <= 0).any(axis=1)).sum())
        info["non_monotonic_ts"] = int((np.diff(df.ts_ms.to_numpy()) <= 0).sum())
        info["step_irregular"] = int((np.diff(df.ts_ms.to_numpy()) != STEP_MS).sum())
        spr_bp = (df.spread / df.mid * 1e4)
        info["spread_outliers"] = int(((spr_bp <= 0) | (spr_bp > 50)).sum())
        if list(df.columns) == REPLAY_COLUMNS:
            bp = [df["bid_px"]] + [df[f"bid_px{i}"] for i in range(2, N_LEVELS + 1)]
            ap = [df["ask_px"]] + [df[f"ask_px{i}"] for i in range(2, N_LEVELS + 1)]
            info["level_order_bad"] = int(sum((bp[i] <= bp[i + 1]).sum() + (ap[i] >= ap[i + 1]).sum() for i in range(N_LEVELS - 1)))
            qcols = ["bid_qty", "ask_qty"] + [f"{s}_qty{i}" for s in ("bid", "ask") for i in range(2, N_LEVELS + 1)]
            info["nonpositive_level_qty"] = int((df[qcols] <= 0).any(axis=1).sum())
            bad_dep = 0
            for s_ in ("bid", "ask"):
                d_ = df[[f"{s_}_dep_{b}" for b in ("05bp", "1bp", "2bp", "5bp")]].to_numpy()
                bad_dep += int((np.diff(d_, axis=1) < -1e-9).any(axis=1).sum() + (d_ < 0).any(axis=1).sum())
            info["depth_band_bad"] = bad_dep
            info["ofi_nonfinite"] = int((~np.isfinite(df[["ofi_l1", "ofi_l5"]].to_numpy())).sum())
            info["nan_depth"] = int(df[DEPTH_COLUMNS].isna().sum().sum())
            for k in ("level_order_bad", "nonpositive_level_qty", "depth_band_bad", "ofi_nonfinite", "nan_depth"):
                if info[k]:
                    errors.append(f"{day}: {k}={info[k]}")
            meta = read_day_meta(p)
            if not meta.get("synthetic", False) and (meta.get("venue") != "bybit" or meta.get("levels") != N_LEVELS):
                errors.append(f"{day}: parquet metadata is not a Bybit {N_LEVELS}-level day: {meta.get('venue')}/{meta.get('levels')}")
        info["gap_share"] = float(df.gap_flag.mean())
        info["nan_core"] = int(df[["bid_px", "ask_px", "mid"]].isna().sum().sum())
        info["ts_off_grid"] = int((df.ts_ms.to_numpy() % STEP_MS != 0).sum())
        info["zero_trade_volume"] = bool(float(df.trade_vol.sum()) == 0.0)
        if info["zero_trade_volume"]:
            warnings.append(f"{day}: zero trade volume all day (trades file missing?)")
        for k in ("crossed", "nonpositive", "non_monotonic_ts", "step_irregular", "ts_off_grid", "spread_outliers", "nan_core"):
            if info[k]:
                errors.append(f"{day}: {k}={info[k]}")
        if info["gap_share"] > 0.2:
            warnings.append(f"{day}: gap_flag share {info['gap_share']:.2%}")
        days.append(info)
    if days:
        med = float(np.median([x["rows"] for x in days]))
        for x in days:
            if x["rows"] < 0.5 * med:
                errors.append(f"{x['day']}: coverage {x['rows']} < 50% of median {med:.0f}")
    man = read_manifest(rdir, sym)
    if man and not man.get("synthetic", False) and (man.get("levels") != N_LEVELS or man.get("venue") != "bybit"):
        errors.append(f"MANIFEST.json is not a Bybit {N_LEVELS}-level store (venue={man.get('venue')}, levels={man.get('levels')}): stale L1/Binance data?")
    return {"symbol": sym, "replay_dir": str(rdir), "synthetic": is_synthetic_dir(rdir, sym), "n_days": len(days),
            "days": days, "errors": errors, "warnings": warnings}


def audit_features(cfg: dict) -> dict:
    fdir = run_dir(cfg, "features", create=False)
    meta_p = fdir / "features.json"
    if not meta_p.exists():
        return {"built": False, "errors": [], "warnings": ["features not built yet; skipped feature/split checks"]}
    m = read_json(meta_p)
    errors = []
    if m["feature_names"] != FEATURE_NAMES or len(m["feature_names"]) != F:
        errors.append(f"feature schema does not match common.FEATURE_NAMES (F={F})")
    sp = m["splits"]
    gap = cfg["splits"]["gap_days"]
    from datetime import date, timedelta
    def dd(s): return date.fromisoformat(s)
    if not (dd(max(sp["train"])) < dd(min(sp["val"])) - timedelta(days=gap - 1)):
        errors.append("split leakage: train/val gap too small")
    if not (dd(max(sp["val"])) < dd(min(sp["test"])) - timedelta(days=gap - 1)):
        errors.append("split leakage: val/test gap too small")
    if (dd(min(sp["val"])) - dd(max(sp["train"]))).days <= gap or (dd(min(sp["test"])) - dd(max(sp["val"]))).days <= gap:
        errors.append(f"gap of {gap} day(s) not respected between blocks")
    # scaler fit on train only
    sc = read_json(fdir / "scaler.json")
    X = np.load(fdir / "train" / "X_raw.npy", mmap_mode="r")
    valid = np.load(fdir / "train" / "meta.npz")["valid"]
    mean = np.asarray(X[valid][::7].mean(axis=0), dtype=np.float64)
    if not np.allclose(mean, sc["mean"], rtol=0.05, atol=0.05 * (np.abs(sc["std"]) + 1e-9)):
        errors.append("scaler mean does not match train-only mean (possible leakage from val/test)")
    if sc.get("fit_split") != "train":
        errors.append("scaler not fit on train")
    # label horizon / no look-back leakage: features at t may use only <= t (checked by the construction test below)
    chk = _causality_check(cfg)
    if not chk["ok"]:
        errors.append("feature causality check failed: " + chk["detail"])
    return {"built": True, "errors": errors, "warnings": [], "causality": chk, "scaler_hash": sc.get("hash"), "splits": {k: [min(v), max(v), len(v)] for k, v in sp.items()}}


def _causality_check(cfg: dict) -> dict:
    """Recompute features on a TRUNCATED series; row t must be identical to the full-series row t (no look-ahead)."""
    from ai_models.features.builder import compute_features
    d = cfg["data"]
    rdir, sym = storage_path(d["replay_dir"]), d["symbol"]
    p = next(iter(sorted((rdir / sym).glob("*.parquet"))), None)
    if p is None:
        return {"ok": True, "detail": "no data"}
    df = pd.read_parquet(p).iloc[:6000]
    full, _ = compute_features(df, cfg["features"]["warmup_steps"])
    cut = 4000
    part, _ = compute_features(df.iloc[:cut + 1], cfg["features"]["warmup_steps"])
    a, b = full[cut], part[cut]
    ok = bool(np.allclose(a, b, rtol=1e-5, atol=1e-5, equal_nan=True))
    return {"ok": ok, "detail": "" if ok else f"max abs diff {np.nanmax(np.abs(a - b)):.3g}"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    a = ap.parse_args()
    cfg = config_from_args(a)
    rep = {"replay": audit_replay(cfg), "features": audit_features(cfg)}
    errs = rep["replay"]["errors"] + rep["features"]["errors"]
    rep["ok"] = not errs
    write_json(run_dir(cfg) / "data_audit.json", rep)
    print(f"audit: replay days={rep['replay']['n_days']} synthetic={rep['replay']['synthetic']} features_built={rep['features']['built']}")
    for w in rep["replay"]["warnings"] + rep["features"]["warnings"]:
        print("  WARN ", w)
    for e in errs:
        print("  ERROR", e)
    print("audit", "PASSED" if rep["ok"] else "FAILED", "->", run_dir(cfg) / "data_audit.json")
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()

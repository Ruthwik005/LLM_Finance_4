"""Serving self-check: latency, output bounds, determinism and bad-input safety of an exported model directory.

    python -m ai_models.serving.selfcheck --model-dir artifacts/models/<name> [--preset fast_smoke --storage <storage>] [--n 300]
With a run (--preset/--storage) it replays real rows of the run's TEST split as states (incl. the 120-step `window`); otherwise it uses a synthetic state.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ai_models.export.export_to_app import add_run_args, config_from_args
from ai_models.quoteo_train import FEATURE_NAMES, run_dir


def make_states(cfg: dict | None, n: int, seed: int = 0, length=64) -> list[dict]:
    rng = np.random.default_rng(seed)
    states = []
    if cfg is not None:
        fdir = run_dir(cfg, "features", create=False) / "test"
        X = np.load(fdir / "X_raw.npy", mmap_mode="r")
        mid = np.load(fdir / "arrays" / "mid.npy", mmap_mode="r")
        valid = np.flatnonzero(np.load(fdir / "meta.npz")["valid"])
        times = np.load(fdir / "meta.npz")["ts_ms"]
        valid = valid[valid >= length]
        for i in rng.choice(valid, n):
            w = np.asarray(X[i - length + 1:i + 1], dtype=np.float64)
            last = dict(zip(FEATURE_NAMES, w[-1]))
            states.append({"window_ts_ms": times[i-length+1:i+1], "mid": float(mid[i]), "spread_bp": last["spread_bp"], "imbalance": last["imbalance"],
                           "micro_minus_mid_bp": last["micro_minus_mid_bp"], "ret_10s_bp": last["ret_20_bp"], "ret_1m_bp": last["ret_120_bp"],
                           "ret_5m_bp": last["ret_600_bp"], "vol_1m_bp": last["rvol_120_bp"], "flow_imbalance_10s": last["flow_imb_20"],
                           "inventory_norm": float(rng.uniform(-1, 1)), "cash_norm": 0.7, "has_news": float(rng.random() < 0.3),
                           "news_score": float(rng.uniform(-1, 1)), "window": w.tolist(), "feature_names": list(FEATURE_NAMES)})
    else:
        for _ in range(n):
            states.append({"mid": 27000.0, "spread_bp": 0.04, "imbalance": float(rng.uniform(-1, 1)), "micro_minus_mid_bp": 0.0,
                           "ret_10s_bp": 0.0, "ret_1m_bp": 0.0, "ret_5m_bp": 0.0, "vol_1m_bp": 1.0, "flow_imbalance_10s": 0.0,
                           "inventory_norm": float(rng.uniform(-1, 1)), "cash_norm": 1.0, "has_news": 0, "news_score": 0.0})
    for state in states:
        if cfg is None:
            state.update(window=rng.normal(size=(length, len(FEATURE_NAMES))), feature_names=list(FEATURE_NAMES),
                         window_ts_ms=np.arange(1, length+1)*500)
        state.update(ts_ms=int(state["window_ts_ms"][-1]), news_on=0, previous_quote=[0.0]*6)
    return states


def check(model_dir: str, cfg: dict | None = None, n: int = 300, timeout_ms: float = 150.0) -> dict:
    from ai_models.serving import load_quoter
    q = load_quoter(model_dir)
    env = q.env
    states = make_states(cfg, n, length=q.L)
    for s in states[:10]:                                   # warm-up (first call allocates)
        q.predict(s)
    q.reset()
    lat, outs, bad_bounds, fallbacks = [], [], 0, 0
    for s in states:
        t = time.perf_counter()
        try:
            o = q.predict(s)
        except Exception:  # noqa: BLE001
            fallbacks += 1
            continue
        dt = (time.perf_counter() - t) * 1e3
        lat.append(dt)
        fallbacks += dt > timeout_ms
        ok = (abs(o["center_bp"]) <= env["max_offset_bp"] + 1e-9 and 0 < o["half_spread_bp"] <= env["max_spread_bp"] / 2 + 1e-9
              and 0 <= o["bid_split"] <= 1 and 0 <= o["ask_split"] <= 1)
        bad_bounds += not ok
        outs.append(o["center_bp"])
    q.reset()
    first = [q.predict(s)["center_bp"] for s in states[:20]]
    q.reset()
    second = [q.predict(s)["center_bp"] for s in states[:20]]
    garbage = [{}, {"mid": float("nan")}, {"mid": "abc", "inventory_norm": None}, {"mid": 27000, "spread_bp": float("inf"), "inventory_norm": 5},
               {"mid": -1, "window": [[1, 2]], "feature_names": ["a"]}, {"mid": 27000, "window": "x", "feature_names": 3}]
    garbage_ok = True
    for g in garbage:
        try:
            q.predict(g)
            garbage_ok = False
        except (ValueError, TypeError, KeyError):
            pass
    try:
        q.predict("not a dict"); non_dict_raises = False
    except ValueError:
        non_dict_raises = True
    lat = np.asarray(lat)
    return {"n": len(lat), "latency_ms_p50": float(np.percentile(lat, 50)), "latency_ms_p95": float(np.percentile(lat, 95)),
            "latency_ms_max": float(lat.max()), "out_of_bounds": int(bad_bounds), "fallbacks_or_timeouts": int(fallbacks),
            "fallback_rate": float(fallbacks / max(1, len(states))), "deterministic": bool(first == second),
            "garbage_input_safe": bool(garbage_ok), "non_dict_raises": non_dict_raises, "mean_center_bp": float(np.mean(outs)),
            "model": q.name, "version": q.version}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_args(ap)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--synthetic-state", action="store_true")
    a = ap.parse_args()
    cfg = None if a.synthetic_state else config_from_args(a)
    print(json.dumps(check(a.model_dir, cfg, a.n), indent=2))


if __name__ == "__main__":
    main()

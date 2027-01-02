"""Validation-only feature screening. Never reads test days or changes the deployed schema."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def screen(frame, horizon=120):
    """Rank IC versus next-minute returns per day, excluding gaps and partial windows."""
    d = frame.reset_index(drop=True)
    mid = d.mid
    volume = d.trade_vol.rolling(20).sum()
    depth = d.bid_dep_2bp + d.ask_dep_2bp
    good = ~d.gap_flag.astype(bool) & d.ts_ms.diff().eq(500)
    clean = good.rolling(120 + horizon + 1).min().shift(-horizon).eq(1)
    target = (mid.shift(-horizon) / mid - 1).where(clean)
    ret = mid.pct_change(fill_method=None)
    signals = pd.DataFrame({
        "imbalance": (d.bid_qty - d.ask_qty) / (d.bid_qty + d.ask_qty),
        "weighted_mid_offset": d.microprice / mid - 1,
        "spread_change": (d.spread / mid).diff(20),
        "order_flow": d.ofi_l5.rolling(20).sum(),
        "trades_per_second": d.trade_n.rolling(20).sum() / 10,
        "realised_volatility": ret.rolling(120).std(),
        "depth_depletion": depth.diff(20).mul(-1),
        "price_impact_proxy": mid.pct_change(20, fill_method=None).abs() / volume.where(volume > 0),
        "liquidity_recovery": depth - depth.rolling(120).min(),
    })
    def rank_ic(x):
        pairs = pd.concat([x, target], axis=1).dropna()
        if len(pairs) < 2 or pairs.nunique().min() < 2:
            return None
        return float(pairs.rank().corr().iloc[0,1])
    return {"usable_rows": int(target.count()), "day_return": float(mid.iloc[-1]/mid.iloc[0]-1),
            "median_depth_2bp": float(depth.median()), "return_std": float(ret.std()),
            "max_abs_step": float(ret.abs().max()), "rank_ic": {k: rank_ic(x) for k,x in signals.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path, help="features/features.json from the training run")
    parser.add_argument("replay", type=Path, help="training Parquet directory for one symbol")
    args = parser.parse_args()
    meta = json.loads(args.features.read_text())
    results = {day: screen(pd.read_parquet(args.replay / f"{day}.parquet")) for day in meta["splits"]["val"]}
    print(json.dumps({"synthetic": meta["synthetic"], "validation": results}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

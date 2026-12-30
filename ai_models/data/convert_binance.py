"""Convert Binance bookTicker + aggTrades daily zips into the 500 ms replay store (backend-compatible parquet).

    python -m ai_models.data.convert_binance --symbol BTCUSDT --start 2023-06-01 --end 2023-06-01
    python -m ai_models.data.convert_binance --symbol BTCUSDT --start 2023-06-01 --end 2023-07-30 --out artifacts/replay --delete-raw

Output: <out>/<SYM>/<YYYY-MM-DD>.parquet, columns per PROJECT_PLAN 3.6 (+ trade_min_px, trade_max_px used by the env).
Bucket = end-of-bucket ts: bucket k covers (k*500-500, k*500]. L1 = last update in the bucket, forward-filled.
Streams the CSV in chunks (bookTicker for BTC is ~15M rows/day); peak memory is a few hundred MB.
Audit rules applied here: drop crossed/locked books and non-positive prices/qty, unit detection (us -> ms), sort by time,
gap_flag = bucket inside a stretch with no L1 update for > 5 s, spread sanity (0-50 bp) drop.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ai_models.common import STEP_MS, STORAGE
from ai_models.data.replay import date_range, day_start_ms, finalize_replay_frame, write_day

BOOK_COLS = ["update_id", "best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty", "transaction_time", "event_time"]
TRADE_COLS = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]


def _to_ms(t: np.ndarray) -> np.ndarray:
    t = t.astype(np.int64)
    return np.where(t > 10**14, t // 1000, t)       # microseconds -> ms (audit: unit detection)


def _read_csv_chunks(zpath: Path, names: list[str], chunksize: int):
    with zipfile.ZipFile(zpath) as z:
        inner = z.namelist()[0]
        with z.open(inner) as fh:
            head = fh.readline().decode().strip().split(",")
        has_header = not head[0].lstrip("-").replace(".", "").isdigit()
        with z.open(inner) as fh:
            yield from pd.read_csv(fh, header=0 if has_header else None, names=None if has_header else names,
                                   chunksize=chunksize, low_memory=False)


def convert_day(book_zip: Path, trade_zip: Path | None, d: str, spread_max_bp: float = 50.0, chunksize: int = 2_000_000):
    t0 = day_start_ms(d)
    n_buckets = 24 * 3600 * 1000 // STEP_MS
    stats = {"rows_in": 0, "rows_dropped": 0}
    parts = []
    for ch in _read_csv_chunks(book_zip, BOOK_COLS, chunksize):
        ch = ch.rename(columns={"best_bid_price": "bid_px", "best_bid_qty": "bid_qty", "best_ask_price": "ask_px", "best_ask_qty": "ask_qty"})
        stats["rows_in"] += len(ch)
        ts = _to_ms(ch["transaction_time"].to_numpy() if "transaction_time" in ch else ch["event_time"].to_numpy())
        ok = (ch.bid_px > 0) & (ch.ask_px > 0) & (ch.bid_qty > 0) & (ch.ask_qty > 0) & (ch.ask_px > ch.bid_px)
        mid = (ch.bid_px + ch.ask_px) / 2
        ok &= ((ch.ask_px - ch.bid_px) / mid * 1e4) <= spread_max_bp
        ok &= (ts > t0 - STEP_MS) & (ts <= t0 + 86_400_000)
        stats["rows_dropped"] += int((~ok).sum())
        ch, ts = ch[ok.to_numpy()], ts[ok.to_numpy()]
        if len(ch) == 0:
            continue
        o = np.argsort(ts, kind="stable")
        b = (-(-(ts[o] - t0) // STEP_MS)).astype(np.int64)    # ceil -> bucket index 1..n
        f = pd.DataFrame({"b": b, "bid_px": ch.bid_px.to_numpy()[o], "bid_qty": ch.bid_qty.to_numpy()[o],
                          "ask_px": ch.ask_px.to_numpy()[o], "ask_qty": ch.ask_qty.to_numpy()[o]})
        g = f.groupby("b", sort=True)
        last = g.last()
        last["n"] = g.size()
        parts.append(last)
    if not parts:
        raise ValueError(f"no usable book rows for {d}")
    book = pd.concat(parts)
    book["_n"] = book["n"]
    agg = book.groupby(level=0).agg({"bid_px": "last", "bid_qty": "last", "ask_px": "last", "ask_qty": "last", "_n": "sum"})
    grid = pd.DataFrame(index=pd.RangeIndex(1, n_buckets + 1, name="b"))
    full = grid.join(agg)
    upd = full["_n"].fillna(0).to_numpy()
    full[["bid_px", "bid_qty", "ask_px", "ask_qty"]] = full[["bid_px", "bid_qty", "ask_px", "ask_qty"]].ffill()
    first_valid = full["bid_px"].first_valid_index()
    full = full.loc[first_valid:]                                 # drop buckets before the first update
    upd = full["_n"].fillna(0).to_numpy()
    idx = np.arange(len(full))
    last_upd_idx = np.maximum.accumulate(np.where(upd > 0, idx, -1))
    stale_ms = ((idx - last_upd_idx) * STEP_MS).astype(np.int32)
    gap = stale_ms > 5000
    # mark the whole stale stretch plus the first bucket after it
    gap = gap | np.r_[gap[1:], False] | (np.r_[False, gap[:-1]] & (upd > 0))
    out = pd.DataFrame({"ts_ms": t0 + full.index.to_numpy().astype(np.int64) * STEP_MS,
                        "bid_px": full.bid_px.to_numpy(), "bid_qty": full.bid_qty.to_numpy(),
                        "ask_px": full.ask_px.to_numpy(), "ask_qty": full.ask_qty.to_numpy(),
                        "n_quote_updates": np.clip(upd, 0, 32000), "stale_ms": stale_ms, "gap_flag": gap})
    # trades
    tr = {k: np.zeros(len(out)) for k in ["trade_n", "trade_vol", "trade_buy_vol", "trade_sell_vol"]}
    last_px = np.full(len(out), np.nan); vwap = np.full(len(out), np.nan)
    tmin = np.full(len(out), np.nan); tmax = np.full(len(out), np.nan)
    if trade_zip is not None and Path(trade_zip).exists():
        tparts = []
        for ch in _read_csv_chunks(trade_zip, TRADE_COLS, chunksize):
            ts = _to_ms(ch["transact_time"].to_numpy())
            maker = ch["is_buyer_maker"].astype(str).str.lower().eq("true").to_numpy()   # true = seller aggressor
            b = (-(-(ts - t0) // STEP_MS)).astype(np.int64)
            q = ch["quantity"].to_numpy(float); p = ch["price"].to_numpy(float)
            f = pd.DataFrame({"b": b, "p": p, "q": q, "pq": p * q, "buy": np.where(~maker, q, 0.0), "sell": np.where(maker, q, 0.0)})
            f = f[(f.b >= 1) & (f.b <= n_buckets) & (f.p > 0)]
            g = f.groupby("b")
            tparts.append(pd.DataFrame({"n": g.size(), "q": g.q.sum(), "pq": g.pq.sum(), "buy": g.buy.sum(), "sell": g.sell.sum(),
                                        "pmin": g.p.min(), "pmax": g.p.max(), "plast": g.p.last()}))
        if tparts:
            t = pd.concat(tparts).groupby(level=0).agg({"n": "sum", "q": "sum", "pq": "sum", "buy": "sum", "sell": "sum",
                                                         "pmin": "min", "pmax": "max", "plast": "last"})
            pos = (t.index.to_numpy() - full.index[0]).astype(np.int64)
            ok = (pos >= 0) & (pos < len(out))
            t, pos = t[ok], pos[ok]
            tr["trade_n"][pos] = t.n.to_numpy(); tr["trade_vol"][pos] = t.q.to_numpy()
            tr["trade_buy_vol"][pos] = t.buy.to_numpy(); tr["trade_sell_vol"][pos] = t.sell.to_numpy()
            last_px[pos] = t.plast.to_numpy(); vwap[pos] = (t.pq / t.q).to_numpy()
            tmin[pos] = t.pmin.to_numpy(); tmax[pos] = t.pmax.to_numpy()
    for k, v in tr.items():
        out[k] = v
    out["last_px"], out["vwap"], out["trade_min_px"], out["trade_max_px"] = last_px, vwap, tmin, tmax
    return finalize_replay_frame(out), stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--start", default="2023-06-01")
    ap.add_argument("--end", default="2023-06-01")
    ap.add_argument("--raw", default=str(STORAGE / "raw/binance/um"))
    ap.add_argument("--out", default=str(STORAGE / "replay"))
    ap.add_argument("--delete-raw", action="store_true", help="delete the raw zips after a successful conversion")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    for d in date_range(a.start, a.end):
        dest = out / a.symbol / f"{d}.parquet"
        if dest.exists() and not a.overwrite:
            print(f"{d}: exists, skip"); continue
        bz = raw / "bookTicker" / a.symbol / f"{a.symbol}-bookTicker-{d}.zip"
        tz = raw / "aggTrades" / a.symbol / f"{a.symbol}-aggTrades-{d}.zip"
        if not bz.exists():
            print(f"{d}: missing {bz.name} (run ai_models.data.download_binance first)"); continue
        df, st = convert_day(bz, tz if tz.exists() else None, d)
        write_day(df, out, a.symbol, d, {"synthetic": False, "source": "data.binance.vision futures/um bookTicker+aggTrades", **st})
        print(f"{d}: {len(df)} rows, gaps={int(df.gap_flag.sum())}, in={st['rows_in']} dropped={st['rows_dropped']} -> {dest}")
        if a.delete_raw:
            bz.unlink(); tz.unlink(missing_ok=True)
    (out / a.symbol / "MANIFEST.json").write_text(json.dumps({"synthetic": False, "symbol": a.symbol, "source": "data.binance.vision"}, indent=2))


if __name__ == "__main__":
    main()

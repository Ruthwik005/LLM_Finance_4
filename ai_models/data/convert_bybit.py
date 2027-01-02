"""Convert Bybit ob500 order-book streams + trade CSVs into the 500 ms replay store (5 levels + depth bands + OFI).

    python -m ai_models.data.convert_bybit --symbol BTCUSDT --start 2023-06-15 --end 2023-06-15
    python -m ai_models.data.convert_bybit --symbol BTCUSDT --start 2023-06-01 --end 2023-06-22 --jobs 4 --backend-out artifacts/replay

Output <out>/<SYM>/<YYYY-MM-DD>.parquet (ts_ms = bucket END, UTC; bucket k covers (k*500-500, k*500]) + MANIFEST.json.

Book reconstruction (each message is `snapshot` or `delta`, JSON lines, qty "0" deletes a level):
  * the FULL 500-level dict per side is kept (deleting the best level must expose level 6); a snapshot CLEARS both sides;
  * CAUSAL buckets: the state emitted for bucket end t contains ONLY messages with ts <= t (a message with ts > t is applied
    after the bucket is emitted); trades likewise fall in (t-500, t];
  * top-5 levels are read only at bucket end; depth bands = cumulative qty within 0.5/1/2/5 bp of the bucket-end mid (full book);
  * ofi_l1 / ofi_l5 = Cont et al. event-based order-flow imbalance accumulated over the bucket's messages
    (level 1 from best price/size changes; level 5 = sum over levels 1-5 of the same per-level formula);
  * gap_flag is set for: > 5 s without a book message (whole stale stretch + first bucket after), a `u` gap (book suspect until
    the next snapshot), out-of-order ts, a re-sync snapshot mid-day (and u restart), and a crossed/locked/empty/<5-level or
    >50 bp-spread book (that bucket repeats the previous valid book state, flagged).
Trades (epoch SECONDS float -> integer ms via ceil): side Buy = taker buy; exact duplicate rows dropped.
`--backend-out DIR` also writes the backend store pair (BTC_<date>.parquet book + BTC_<date>_trades.parquet prints).
"""
from __future__ import annotations

import argparse
import heapq
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import orjson
    _loads = orjson.loads
except ImportError:                                   # slower fallback
    _loads = json.loads

from ai_models.common import DEPTH_BANDS_BP, N_LEVELS, REPLAY_COLUMNS, STEP_MS, STORAGE
from ai_models.data.download_bybit import DEFAULT_RAW, book_path, trade_path
from ai_models.data.replay import date_range, day_start_ms, finalize_replay_frame, read_day_meta, write_day

DAY_MS = 86_400_000
N_BUCKETS = DAY_MS // STEP_MS
SPREAD_MAX_BP = 50.0
STALE_GAP_MS = 5000
NB = len(DEPTH_BANDS_BP)


def _ofi_side(old: list, new: list, n: int, bid: bool) -> tuple[float, float]:
    """Cont OFI per level, returns (level1, sum over first n levels). old/new = [(price, qty)] best-first."""
    tot = l1 = 0.0
    for i in range(min(n, len(old), len(new))):
        po, qo = old[i]
        pn, qn = new[i]
        if bid:
            e = (qn if pn >= po else 0.0) - (qo if pn <= po else 0.0)
        else:
            e = (qo if pn >= po else 0.0) - (qn if pn <= po else 0.0)
        if i == 0:
            l1 = e
        tot += e
    return l1, tot


def _bands(book: dict, mid: float, bid: bool) -> list[float]:
    """Cumulative qty with price within X bp of mid for each DEPTH_BANDS_BP (full book)."""
    if not book:
        return [0.0] * NB
    px = np.fromiter(book.keys(), float, len(book))
    q = np.fromiter(book.values(), float, len(book))
    dist = (mid - px if bid else px - mid) / mid * 1e4
    return [float(q[dist <= x + 1e-9].sum()) for x in DEPTH_BANDS_BP]


def rebuild_book(book_zip: Path, t0: int, stats: dict):
    """Stream the ob500 file and return per-bucket lists for bucket ends t0+500 .. t0+86.4M."""
    bids: dict[float, float] = {}
    asks: dict[float, float] = {}
    tb: list = []                                     # top-5 caches, best first
    ta: list = []
    L = N_LEVELS
    bk_rows: list = [None] * N_BUCKETS                # per bucket: tuple of 5*4 level values + 8 bands (None = no valid book yet)
    ofi1 = np.zeros(N_BUCKETS)
    ofi5 = np.zeros(N_BUCKETS)
    nmsg = np.zeros(N_BUCKETS, dtype=np.int32)
    flag = np.zeros(N_BUCKETS, dtype=bool)
    nb = 1                                            # next bucket index (1-based) to emit; its end = t0 + nb*STEP_MS
    cur_bk = None                                     # last VALID emitted book tuple
    cached = None                                     # (tuple|None valid?) for the current un-dirty state
    dirty = True
    b_ofi1 = b_ofi5 = 0.0
    b_n = 0
    b_flag = False
    suspect = False                                   # u-gap seen, cleared by the next snapshot
    last_u = None
    last_ts = None
    n_live = False

    def make_row():
        """Compute the bucket-end row from current state, or None if the book is not usable."""
        if len(tb) < L or len(ta) < L:
            return None
        b1, a1 = tb[0][0], ta[0][0]
        if not (b1 > 0 and a1 > b1):
            return None
        mid = (b1 + a1) / 2.0
        if (a1 - b1) / mid * 1e4 > SPREAD_MAX_BP:
            return None
        if any(q <= 0 for _, q in tb) or any(q <= 0 for _, q in ta):
            return None
        return (tuple(p for p, _ in tb) + tuple(q for _, q in tb) + tuple(p for p, _ in ta) + tuple(q for _, q in ta)
                + tuple(_bands(bids, mid, True)) + tuple(_bands(asks, mid, False)))

    def emit_until(ts_limit: int):
        """Emit every bucket whose end is < ts_limit (i.e. bucket end t with ts_limit > t: messages at ts == t are already applied)."""
        nonlocal nb, dirty, cached, cur_bk, b_ofi1, b_ofi5, b_n, b_flag
        while nb <= N_BUCKETS and t0 + nb * STEP_MS < ts_limit:
            i = nb - 1
            if dirty:
                cached = make_row()
                dirty = False
            bad = cached is None and n_live
            if cached is not None:
                cur_bk = cached
            if bad:
                stats["invalid_book_buckets"] += 1
                if cur_bk is not None and (len(tb) and len(ta) and tb[0][0] >= ta[0][0]):
                    stats["crossed_buckets"] += 1
            bk_rows[i] = cur_bk if (cached is not None or (bad and cur_bk is not None)) else None
            ofi1[i], ofi5[i], nmsg[i] = b_ofi1, b_ofi5, b_n
            flag[i] = b_flag or bad or suspect
            b_ofi1 = b_ofi5 = 0.0
            b_n = 0
            b_flag = False
            nb += 1

    opener = zipfile.ZipFile(book_zip)
    with opener.open(opener.namelist()[0]) as fh:
        for line in fh:
            m = _loads(line)
            ts = m["ts"]
            stats["messages"] += 1
            if last_ts is not None and ts < last_ts:
                stats["ts_back"] += 1
                ts = last_ts
                b_flag = True
            last_ts = ts
            if ts > t0 + DAY_MS:
                emit_until(t0 + DAY_MS + 1)           # finalise the whole day with the state as of the day end
                break
            emit_until(ts)
            d = m["data"]
            u = d["u"]
            if m["type"] == "snapshot":
                stats["snapshots"] += 1
                if n_live:
                    stats["resyncs"] += 1
                    b_flag = True
                    if u == 1:
                        stats["u_restarts"] += 1
                bids = {float(p): float(q) for p, q in d["b"] if float(q) > 0}
                asks = {float(p): float(q) for p, q in d["a"] if float(q) > 0}
                tb = heapq.nlargest(L, bids.items())
                ta = heapq.nsmallest(L, asks.items())
                suspect = False
                n_live = True
                dirty = True
                last_u = u
                b_n += 1
                continue
            if not n_live:
                continue                              # delta before any snapshot: unusable
            if last_u is not None and u != last_u + 1:
                stats["u_gaps"] += 1
                suspect = True
                b_flag = True
            last_u = u
            b_n += 1
            dirty = True
            # ---- bids ----
            thr = tb[L - 1][0] if len(tb) >= L else -1.0
            hit = False
            dele = False
            upd: dict[float, float] = {}
            for p, q in d["b"]:
                pf = float(p); qf = float(q)
                if pf >= thr:
                    hit = True
                    upd[pf] = qf
                    if qf == 0:
                        dele = True
                if qf == 0:
                    bids.pop(pf, None)
                else:
                    bids[pf] = qf
            if hit:
                if dele or len(tb) < L:
                    new = heapq.nlargest(L, bids.items())
                else:
                    mm = dict(tb); mm.update(upd)
                    new = sorted(mm.items(), reverse=True)[:L]
                o1, o5 = _ofi_side(tb, new, L, True)
                b_ofi1 += o1; b_ofi5 += o5
                tb = new
            # ---- asks ----
            thr = ta[L - 1][0] if len(ta) >= L else float("inf")
            hit = False
            dele = False
            upd = {}
            for p, q in d["a"]:
                pf = float(p); qf = float(q)
                if pf <= thr:
                    hit = True
                    upd[pf] = qf
                    if qf == 0:
                        dele = True
                if qf == 0:
                    asks.pop(pf, None)
                else:
                    asks[pf] = qf
            if hit:
                if dele or len(ta) < L:
                    new = heapq.nsmallest(L, asks.items())
                else:
                    mm = dict(ta); mm.update(upd)
                    new = sorted(mm.items())[:L]
                o1, o5 = _ofi_side(ta, new, L, False)
                b_ofi1 += o1; b_ofi5 += o5
                ta = new
        else:
            emit_until(t0 + DAY_MS + 1)               # file ended early: carry the last state to the day end
    opener.close()
    # a u-gap episode is flagged at emit time through `suspect`; the flag of the bucket holding the event itself is set there too
    return bk_rows, ofi1, ofi5, nmsg, flag


def read_trades(trade_gz: Path, t0: int) -> pd.DataFrame:
    """Trades as (ms, side_buy, price, size), integer ms via ceil (strictly causal), deduped, time-sorted."""
    df = pd.read_csv(trade_gz, usecols=["timestamp", "side", "size", "price", "trdMatchID"],
                     dtype={"timestamp": "float64", "side": "category", "trdMatchID": "string"})
    df = df.drop_duplicates()
    ms = np.ceil(df["timestamp"].to_numpy() * 1000 - 1e-4).astype(np.int64)     # ceil (tiny float-noise tolerance): never moves a print earlier
    out = pd.DataFrame({"ms": ms, "buy": (df["side"].astype(str).to_numpy() == "Buy"),
                        "price": df["price"].to_numpy(float), "size": df["size"].to_numpy(float)})
    out = out[(out.ms > t0 - STEP_MS) & (out.ms <= t0 + DAY_MS) & (out.price > 0) & (out.size > 0)]
    return out.sort_values("ms", kind="stable").reset_index(drop=True)


def convert_day(book_zip: Path, trade_gz: Path | None, d: str):
    t0 = day_start_ms(d)
    stats = {k: 0 for k in ("messages", "snapshots", "resyncs", "u_restarts", "u_gaps", "ts_back", "invalid_book_buckets",
                            "crossed_buckets", "trades", "trades_dropped", "trades_file_missing")}
    t_start = time.time()
    bk_rows, ofi1, ofi5, nmsg, flag = rebuild_book(book_zip, t0, stats)
    valid = np.array([r is not None for r in bk_rows])
    if not valid.any():
        raise ValueError(f"no usable book for {d}")
    first = int(np.argmax(valid))
    idx = np.arange(first, N_BUCKETS)
    BK = np.array([bk_rows[i] for i in idx], dtype=np.float64)
    # any bucket with no book yet inside the range (cannot happen after the first valid, rows are carried forward) -> guard
    nm = nmsg[first:]
    pos = np.arange(len(nm))
    last_upd = np.maximum.accumulate(np.where(nm > 0, pos, -1))
    stale_ms = ((pos - last_upd) * STEP_MS).astype(np.int32)
    stale = stale_ms > STALE_GAP_MS
    gap = stale | (np.r_[False, stale[:-1]] & (nm > 0)) | flag[first:]      # causal: gap[t] depends on buckets <= t only
    L = N_LEVELS
    cols = {"ts_ms": t0 + (idx + 1).astype(np.int64) * STEP_MS}
    for k in range(L):
        sfx = "" if k == 0 else str(k + 1)
        cols[f"bid_px{sfx}"] = BK[:, k]
        cols[f"bid_qty{sfx}"] = BK[:, L + k]
        cols[f"ask_px{sfx}"] = BK[:, 2 * L + k]
        cols[f"ask_qty{sfx}"] = BK[:, 3 * L + k]
    for j, x in enumerate(["05bp", "1bp", "2bp", "5bp"]):
        cols[f"bid_dep_{x}"] = BK[:, 4 * L + j]
        cols[f"ask_dep_{x}"] = BK[:, 4 * L + NB + j]
    cols["ofi_l1"], cols["ofi_l5"] = ofi1[first:], ofi5[first:]
    cols["n_quote_updates"] = np.clip(nm, 0, 32000)
    cols["stale_ms"] = stale_ms
    cols["gap_flag"] = gap
    out = pd.DataFrame(cols)
    # ---- trades in (t-500, t] ----
    n = len(out)
    tcols = {k: np.zeros(n) for k in ["trade_n", "trade_vol", "trade_buy_vol", "trade_sell_vol"]}
    last_px = np.full(n, np.nan); vwap = np.full(n, np.nan); tmin = np.full(n, np.nan); tmax = np.full(n, np.nan)
    tr = None
    if trade_gz is not None and Path(trade_gz).exists():
        tr = read_trades(Path(trade_gz), t0)
        stats["trades"] = int(len(tr))
        b = (-(-(tr.ms.to_numpy() - t0) // STEP_MS)).astype(np.int64)        # ceil -> 1-based bucket index
        ok = (b >= first + 1) & (b <= N_BUCKETS)
        stats["trades_dropped"] = int((~ok).sum())
        f = pd.DataFrame({"b": b[ok] - (first + 1), "p": tr.price.to_numpy()[ok], "q": tr["size"].to_numpy()[ok],
                          "buy": np.where(tr.buy.to_numpy()[ok], tr["size"].to_numpy()[ok], 0.0),
                          "sell": np.where(~tr.buy.to_numpy()[ok], tr["size"].to_numpy()[ok], 0.0)})
        f["pq"] = f.p * f.q
        g = f.groupby("b")
        t = pd.DataFrame({"n": g.size(), "q": g.q.sum(), "pq": g.pq.sum(), "buy": g.buy.sum(), "sell": g.sell.sum(),
                          "pmin": g.p.min(), "pmax": g.p.max(), "plast": g.p.last()})
        p_ = t.index.to_numpy()
        tcols["trade_n"][p_] = t.n.to_numpy(); tcols["trade_vol"][p_] = t.q.to_numpy()
        tcols["trade_buy_vol"][p_] = t.buy.to_numpy(); tcols["trade_sell_vol"][p_] = t.sell.to_numpy()
        last_px[p_] = t.plast.to_numpy(); vwap[p_] = (t.pq / t.q).to_numpy()
        tmin[p_] = t.pmin.to_numpy(); tmax[p_] = t.pmax.to_numpy()
    for k, v in tcols.items():
        out[k] = v
    out["last_px"], out["vwap"], out["trade_min_px"], out["trade_max_px"] = last_px, vwap, tmin, tmax
    stats["trades_file_missing"] = int(tr is None)
    if tr is None:
        print(f"WARNING {d}: trades file missing, trade features are all zero and the day is flagged", flush=True)
        out["gap_flag"] = True
        gap = np.ones(n, dtype=bool)
    stats["rows"] = int(n)
    stats["gap_buckets"] = int(gap.sum())
    stats["first_bucket_ms"] = int(out.ts_ms.iloc[0])
    stats["seconds"] = round(time.time() - t_start, 1)
    return finalize_replay_frame(out), tr, stats


def backend_frames(df: pd.DataFrame, tr: pd.DataFrame | None):
    """Backend store pair. Book: ts_ms,bid,ask,bid_qty,ask_qty (+ all other replay columns, level 1 keeps the backend names).
    Trades: ts_ms,price,qty,side('buy'|'sell'); ts_ms is shifted by +499 ms so the store's floor((ts-t0)/500) grid index equals the
    row of the bucket (t-500, t] the print belongs to (the store treats row i as [t0+i*500, +500))."""
    book = df.rename(columns={"bid_px": "bid", "ask_px": "ask"})
    book = book[["ts_ms", "bid", "ask", "bid_qty", "ask_qty"] + [c for c in REPLAY_COLUMNS
                if c not in ("ts_ms", "bid_px", "ask_px", "bid_qty", "ask_qty")]]
    prints = None
    if tr is not None and len(tr):
        t0 = int(df.ts_ms.iloc[0]) - STEP_MS
        b_end = t0 + (-(-(tr.ms.to_numpy() - t0) // STEP_MS)) * STEP_MS
        keep = b_end >= int(df.ts_ms.iloc[0])
        prints = pd.DataFrame({"ts_ms": (tr.ms.to_numpy() + STEP_MS - 1)[keep].astype(np.int64),
                               "price": tr.price.to_numpy()[keep], "qty": tr["size"].to_numpy()[keep],
                               "side": np.where(tr.buy.to_numpy()[keep], "buy", "sell")})
    return book, prints


def _num_rows(path: Path) -> int:
    try:
        import pyarrow.parquet as pq
        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:  # noqa: BLE001
        return 0


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _worker(args):
    sym, d, raw, out, backend_out, overwrite = args
    try:
        dest = Path(out) / sym / f"{d}.parquet"
        short = sym.removesuffix("USDT")
        bfile = Path(backend_out) / f"{short}_{d}.parquet" if backend_out else None
        if dest.exists() and not overwrite and (bfile is None or bfile.exists()):
            meta = read_day_meta(dest)
            if meta.get("venue") == "bybit" and meta.get("levels") == N_LEVELS and not meta.get("synthetic", False):
                return d, "skip", None
        bz = book_path(Path(raw), sym, d)
        tz = trade_path(Path(raw), sym, d)
        if not bz.exists():
            return d, "missing-book", None
        df, tr, st = convert_day(bz, tz if tz.exists() else None, d)
        meta = {"synthetic": False, "venue": "bybit", "levels": N_LEVELS, "source_depth": "ob500", "symbol": sym, **st}
        write_day(df, Path(out), sym, d, meta)
        if backend_out:
            book, prints = backend_frames(df, tr)
            bo = Path(backend_out)
            bo.mkdir(parents=True, exist_ok=True)
            _atomic_parquet(book, bfile)
            if prints is not None:
                _atomic_parquet(prints, bo / f"{short}_{d}_trades.parquet")
        return d, "ok", st
    except Exception as e:  # noqa: BLE001 - one bad day must not abort the run
        import traceback
        traceback.print_exc()
        return d, f"error: {type(e).__name__}: {e}", None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", "--symbols", dest="symbol", default="BTCUSDT", help="one symbol or a comma list")
    ap.add_argument("--start", default="2023-06-01")
    ap.add_argument("--end", default="2023-06-01")
    ap.add_argument("--raw", default=str(DEFAULT_RAW))
    ap.add_argument("--out", default=str(STORAGE / "replay"))
    ap.add_argument("--backend-out", default=None, help="also write the backend store pair (BTC_<date>.parquet + _trades) here, e.g. artifacts/replay")
    ap.add_argument("--jobs", type=int, default=max(1, min(2, os.cpu_count() or 1)), help="days converted in parallel (default min(cpus, 2); ~50 MB RAM/day)")
    ap.add_argument("--delete-raw", action="store_true", help="delete the raw files after a successful conversion")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    failed = []
    for sym in a.symbol.split(","):
        days = date_range(a.start, a.end)
        tasks = [(sym, d, a.raw, a.out, a.backend_out, a.overwrite) for d in days]
        results = {}
        if a.jobs > 1:
            with ProcessPoolExecutor(a.jobs) as ex:
                it = ex.map(_worker, tasks)
                for d, status, st in it:
                    results[d] = (status, st)
                    _report(d, status, st)
        else:
            for t in tasks:
                d, status, st = _worker(t)
                results[d] = (status, st)
                _report(d, status, st)
        mp = Path(a.out) / sym / "MANIFEST.json"
        man = json.loads(mp.read_text()) if mp.exists() else {}
        man.update({"synthetic": False, "venue": "bybit", "source": "bybit_linear_ob500", "levels": N_LEVELS,
                    "source_depth": "ob500", "symbol": sym})
        man.setdefault("days", {})
        for d, (status, st) in results.items():
            if status == "ok":
                man["days"][d] = {k: st[k] for k in ("rows", "messages", "snapshots", "resyncs", "u_gaps", "u_restarts", "ts_back",
                                                    "invalid_book_buckets", "crossed_buckets", "gap_buckets", "trades", "trades_dropped", "trades_file_missing")}
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(man, indent=2))
        if a.backend_out:
            written = [d for d, (s_, _) in results.items() if s_ in ("ok", "skip")]
            if written:
                bm = Path(a.backend_out) / "manifest.json"
                bman = json.loads(bm.read_text()) if bm.exists() else {}
                ents = [e for e in bman.get("files", []) if isinstance(e, dict)]
                if bman.get("synthetic", True) or "SYNTHETIC" in str(bman.get("note", "")) or any(e.get("synthetic") for e in ents):
                    ents = [e for e in ents if not e.get("synthetic")]   # stale synthetic demo store: drop its files from the listing
                short = sym.removesuffix("USDT")
                have = {(e.get("symbol"), e.get("date")): e for e in ents}
                for d in written:
                    if (Path(a.backend_out) / f"{short}_{d}.parquet").exists():
                        have[(short, d)] = {"symbol": short, "date": d, "synthetic": False, "venue": "bybit",
                                            "rows": int((results[d][1] or {}).get("rows") or _num_rows(Path(a.out) / sym / f"{d}.parquet"))}
                bman.pop("note", None)
                bman.update({"synthetic": False, "source": "bybit_linear_ob500", "levels": N_LEVELS,
                             "files": sorted(have.values(), key=lambda e: (e["symbol"], e["date"]))})
                bm.write_text(json.dumps(bman, indent=2))
        failed += [f"{sym} {d}: {st_}" for d, (st_, _) in results.items() if st_.startswith("error") or st_ == "missing-book"]
        if a.delete_raw:
            for d, (status, _) in results.items():
                if status == "ok":
                    book_path(Path(a.raw), sym, d).unlink(missing_ok=True)
                    trade_path(Path(a.raw), sym, d).unlink(missing_ok=True)
    if failed:
        print("FAILED days:\n  " + "\n  ".join(failed), file=sys.stderr, flush=True)
        sys.exit(1)


def _report(d: str, status: str, st: dict | None) -> None:
    if st:
        print(f"{d}: {st['rows']} rows, gaps={st['gap_buckets']}, msgs={st['messages']} snaps={st['snapshots']} resync={st['resyncs']} "
              f"u_gaps={st['u_gaps']} crossed={st['crossed_buckets']} invalid={st['invalid_book_buckets']} trades={st['trades']} "
              f"({st['seconds']}s)", flush=True)
    else:
        print(f"{d}: {status}", flush=True)


if __name__ == "__main__":
    main()

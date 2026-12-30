"""Convert Binance public data (data.binance.vision) into the replay format (500 ms grid)."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from ..instruments import INSTRUMENTS
from .demo import STEP_MS

BASE = "https://data.binance.vision/data/futures/um/daily"


def _read_zip_csv(blob: bytes, names: list[str]) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        with z.open(z.namelist()[0]) as f:
            raw = f.read()
    df = pd.read_csv(io.BytesIO(raw), header=0)
    if df.columns[0] not in names and not df.columns[0].isalpha():
        df = pd.read_csv(io.BytesIO(raw), header=None, names=names)
    return df


def convert(symbol_bn: str, date: str, book_df: pd.DataFrame, trades_df: pd.DataFrame, out_dir: Path) -> list[Path]:
    sym = next((k for k, v in INSTRUMENTS.items() if v.binance_symbol == symbol_bn), None)
    if sym is None:
        raise SystemExit(f"unsupported symbol {symbol_bn}; supported: {[v.binance_symbol for v in INSTRUMENTS.values()]}")
    tcol = "transaction_time" if "transaction_time" in book_df else "event_time"
    b = book_df.rename(columns={"best_bid_price": "bid", "best_ask_price": "ask",
                                "best_bid_qty": "bid_qty", "best_ask_qty": "ask_qty"})
    b = b[[tcol, "bid", "ask", "bid_qty", "ask_qty"]].rename(columns={tcol: "ts_ms"})
    b["ts_ms"] = (b["ts_ms"] // STEP_MS) * STEP_MS
    b = b.groupby("ts_ms").last()
    grid = np.arange(b.index.min(), b.index.max() + STEP_MS, STEP_MS)
    b = b.reindex(grid).ffill()
    b.index.name = "ts_ms"
    b = b.reset_index()
    t = trades_df.rename(columns={"quantity": "qty", "transaction_time": "ts_ms"})
    t["side"] = np.where(t["is_buyer_maker"].astype(str).str.lower().isin(["true", "1"]), "sell", "buy")
    t = t[["ts_ms", "price", "qty", "side"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = out_dir / f"{sym}_{date}.parquet"
    p2 = out_dir / f"{sym}_{date}_trades.parquet"
    b.astype({"ts_ms": "int64"}).to_parquet(p1, index=False)
    t.astype({"ts_ms": "int64"}).to_parquet(p2, index=False)
    mf = out_dir / "manifest.json"
    man = json.loads(mf.read_text()) if mf.exists() else {"files": []}
    if man.get("synthetic"):
        man = {"files": []}   # real data replaces the synthetic set
        for old in list(out_dir.glob("*.parquet")):
            if old not in (p1, p2):
                old.unlink()
    man["synthetic"] = False
    man["files"] = [f for f in man.get("files", []) if not (f["symbol"] == sym and f["date"] == date)]
    man["files"].append({"symbol": sym, "date": date, "synthetic": False, "rows": int(len(b)), "source": "data.binance.vision"})
    mf.write_text(json.dumps(man, indent=2))
    return [p1, p2]


def download_and_convert(symbol_bn: str, date: str, out_dir: Path, book_file: str | None = None,
                         trades_file: str | None = None) -> list[Path]:
    def get(kind: str, local: str | None) -> bytes:
        if local:
            return Path(local).read_bytes()
        url = f"{BASE}/{kind}/{symbol_bn}/{symbol_bn}-{kind}-{date}.zip"
        r = httpx.get(url, timeout=300, follow_redirects=True)
        r.raise_for_status()
        return r.content

    book = _read_zip_csv(get("bookTicker", book_file),
                         ["update_id", "best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty",
                          "transaction_time", "event_time"])
    trades = _read_zip_csv(get("aggTrades", trades_file),
                           ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id",
                            "transaction_time", "is_buyer_maker"])
    return convert(symbol_bn, date, book, trades, out_dir)

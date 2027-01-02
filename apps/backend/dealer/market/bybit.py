"""Register Bybit replay files produced by the ai_models converter (`--backend-out`) with the backend replay store.

The converter (`python ai_models/quoteo_train.py data`) does the heavy work (ob500 rebuild on the 500 ms grid, trades, 5 levels) and
writes `<SYM>_<date>.parquet` + `<SYM>_<date>_trades.parquet`. This module validates those files and updates the
manifest; importing real data REPLACES the synthetic demo files in the replay directory.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from ..instruments import INSTRUMENTS

BOOK_COLS = ["ts_ms", "bid", "ask", "bid_qty", "ask_qty"]
LEVEL_COLS = [f"{s}_{k}{i}" for s in ("bid", "ask") for k in ("px", "qty") for i in range(2, 6)]


def import_bybit(symbol_venue: str, date: str, out_dir: Path, src: str | None = None) -> list[Path]:
    sym = next((k for k, v in INSTRUMENTS.items() if v.venue_symbol == symbol_venue), None)
    if sym is None:
        raise SystemExit(f"unsupported symbol {symbol_venue}; supported: {[v.venue_symbol for v in INSTRUMENTS.values()]}")
    out_dir = Path(out_dir)
    src_dir = Path(src) if src else out_dir
    b_src, t_src = src_dir / f"{sym}_{date}.parquet", src_dir / f"{sym}_{date}_trades.parquet"
    if not b_src.exists() or not t_src.exists():
        raise SystemExit(f"converter output not found in {src_dir} ({b_src.name}, {t_src.name}). Run the ai_models Bybit "
                         f"converter with --backend-out {src_dir} first (python ai_models/quoteo_train.py data ... --backend-out DIR).")
    book = pd.read_parquet(b_src)
    miss = [c for c in BOOK_COLS + LEVEL_COLS if c not in book.columns]
    if miss:
        raise SystemExit(f"{b_src.name} lacks required columns (need 5 book levels): {miss}")
    out_dir.mkdir(parents=True, exist_ok=True)
    p1, p2 = out_dir / b_src.name, out_dir / t_src.name
    if b_src.resolve() != p1.resolve():
        shutil.copyfile(b_src, p1)
        shutil.copyfile(t_src, p2)
    mf = out_dir / "manifest.json"
    man = json.loads(mf.read_text()) if mf.exists() else {"files": []}
    if man.get("synthetic", False) and mf.exists():
        man = {"files": []}   # real data replaces the synthetic set
        for old in list(out_dir.glob("*.parquet")):
            if old not in (p1, p2):
                old.unlink()
    man["synthetic"] = False
    man["source"] = "bybit_linear_ob500"
    man["files"] = [f for f in man.get("files", []) if not (f["symbol"] == sym and f["date"] == date)]
    man["files"].append({"symbol": sym, "date": date, "synthetic": False, "rows": int(len(book)), "venue": "bybit",
                         "levels": 5, "source": "bybit_linear_ob500"})
    mf.write_text(json.dumps(man, indent=2))
    return [p1, p2, mf]

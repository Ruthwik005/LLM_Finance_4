"""Replay-store helpers: the 500 ms parquet format (`<store>/<SYM>/<date>.parquet`, ts_ms = bucket END, UTC).

Level 1 lives in bid_px/bid_qty/ask_px/ask_qty; levels 2..5, cumulative depth bands and OFI are extra columns (common.REPLAY_COLUMNS)."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ai_models.common import REPLAY_COLUMNS, STEP_MS


def date_range(start: str, end: str) -> list[str]:
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    return [(d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]


def day_start_ms(d: str) -> int:
    return int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp() * 1000)


def finalize_replay_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns + enforce dtypes/column order. `df` must hold ts_ms, bid/ask px/qty (level 1), levels 2..5,
    depth bands, ofi_l1/ofi_l5, n_quote_updates, trade_*, last_px, vwap, trade_min_px, trade_max_px, stale_ms, gap_flag
    (mid/spread/microprice are derived here from level 1)."""
    missing = [c for c in REPLAY_COLUMNS if c not in df.columns and c not in ("mid", "spread", "microprice")]
    if missing:
        raise KeyError(f"replay frame is missing columns: {missing}")
    df = df.copy()
    df["mid"] = (df["bid_px"] + df["ask_px"]) / 2.0
    df["spread"] = df["ask_px"] - df["bid_px"]
    tot = (df["bid_qty"] + df["ask_qty"]).replace(0, np.nan)
    df["microprice"] = ((df["bid_px"] * df["ask_qty"] + df["ask_px"] * df["bid_qty"]) / tot).fillna(df["mid"])
    df["last_px"] = df["last_px"].ffill().fillna(df["mid"])
    df["vwap"] = df["vwap"].fillna(df["last_px"])
    df = df[REPLAY_COLUMNS]
    df = df.astype({"ts_ms": "int64", "stale_ms": "int32", "n_quote_updates": "int16", "trade_n": "int32",
                    "gap_flag": "bool"})
    return df.reset_index(drop=True)


def write_day(df: pd.DataFrame, out_dir: Path, symbol: str, d: str, meta: dict | None = None) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq
    p = Path(out_dir) / symbol / f"{d}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    md = dict(table.schema.metadata or {})
    md[b"quoteo_meta"] = json.dumps(meta or {}).encode()
    table = table.replace_schema_metadata(md)
    pq.write_table(table, p.with_suffix(".tmp"), compression="zstd")
    p.with_suffix(".tmp").replace(p)
    return p


def read_manifest(replay_dir: Path, symbol: str) -> dict:
    m = Path(replay_dir) / symbol / "MANIFEST.json"
    return json.loads(m.read_text()) if m.exists() else {}


def read_day_meta(path: Path) -> dict:
    import pyarrow.parquet as pq
    md = pq.read_schema(path).metadata or {}
    return json.loads(md.get(b"quoteo_meta", b"{}"))


def load_days(replay_dir: Path, symbol: str, dates: list[str], columns: list[str] | None = None) -> pd.DataFrame:
    frames = []
    for d in dates:
        p = Path(replay_dir) / symbol / f"{d}.parquet"
        if not p.exists():
            continue
        f = pd.read_parquet(p, columns=columns)
        f["day"] = d
        frames.append(f)
    if not frames:
        raise FileNotFoundError(f"no replay files for {symbol} in {replay_dir} ({dates[0]}..{dates[-1]})")
    return pd.concat(frames, ignore_index=True)


def is_synthetic_dir(replay_dir: Path, symbol: str) -> bool:
    m = Path(replay_dir) / symbol / "MANIFEST.json"
    if m.exists():
        return bool(json.loads(m.read_text()).get("synthetic", False))
    return False

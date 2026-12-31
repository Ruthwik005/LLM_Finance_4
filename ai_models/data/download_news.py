"""News data: REQUIRED Hugging Face subset (market-wide stock news) + a labelled SYNTHETIC generator for smoke runs.

Required dataset: Brianferrell787/financial-news-multisource, folder data/yahoo_finance_felixdrinkall/
(card: minute-level, 2017-2023, gated with AUTOMATIC approval, research use only). Columns: date (ISO8601 UTC string),
text (title + body), extra_fields (JSON: stocks/tickers, time_precision, url, publisher).

HONEST SCOPE: this is STOCK news, not crypto. It is used as MARKET-WIDE SENTIMENT (aggregated over all tickers, never matched to
the traded crypto). Experiment E2 (and its time-shuffled placebo) measures whether it helps; no news-alpha claim is made.

Run from the REPO ROOT (the folder that contains ai_models/):
    huggingface-cli login                                   # once; first accept the terms on the dataset page (auto-approved)
    python -m ai_models.data.download_news hf --subset yahoo_finance_felixdrinkall                 # ~31 MB, one parquet shard
    python -m ai_models.data.download_news prepare-hf --start 2023-06-01 --end 2023-07-31          # -> storage/news/news.parquet
    python -m ai_models.data.download_news verify --start 2023-06-01 --end 2023-07-30              # exit 1 if any day has < 20 headlines
    python -m ai_models.data.download_news synthetic --start 2023-06-01 --end 2023-06-12           # SYNTHETIC, smoke runs only
(`hf` accepts --start/--end too and then also runs prepare-hf for that window.)

Output schema (news.parquet): news_id, published_at_utc (datetime64[ns, UTC]), headline, tickers, source, raw_tz_assumed ('UTC'),
time_precision, news_matched (False), news_scope ('market_wide').

REJECTED datasets (do not use): Kaggle Benzinga analyst ratings (ends about 2020, no overlap with the 2023 Binance window),
FNSPID, Tardis (paid / out of scope).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ai_models.common import STORAGE
from ai_models.data.replay import day_start_ms, date_range

HF_REPO = "Brianferrell787/financial-news-multisource"
RAW_DIR = STORAGE / "raw/news/hf"
NEWS_PQ = STORAGE / "news/news.parquet"
MIN_PER_DAY = 20
SUBSET = "yahoo_finance_felixdrinkall"

POS = ["surges", "beats", "record", "upgrade", "gains", "strong growth", "profit rises", "bullish rally", "approves"]
NEG = ["plunges", "misses", "downgrade", "losses", "lawsuit", "weak demand", "profit falls", "bearish selloff", "probe"]
NEU = ["announces", "schedules", "files report", "appoints", "reiterates", "holds meeting", "updates guidance format"]


def synthetic(start: str, end: str, per_day: int, seed: int, out: Path) -> Path:
    rng = np.random.default_rng(seed)
    rows = []
    for d in date_range(start, end):
        t0 = day_start_ms(d)
        for ms in np.sort(rng.integers(0, 24 * 3600 * 1000, per_day)):
            kind = rng.choice(3, p=[0.3, 0.3, 0.4])
            word = rng.choice([POS, NEG, NEU][kind])
            h = f"ILLUSTRATIVE: Company {rng.integers(1, 99)} {word} (synthetic headline, unrelated to the instrument)"
            rows.append((hashlib.md5(f"{d}{ms}{h}".encode()).hexdigest()[:16], pd.Timestamp(t0 + int(ms), unit="ms", tz="UTC"), h))
    df = pd.DataFrame(rows, columns=["news_id", "published_at_utc", "headline"])
    df["tickers"] = [["SYNTH"]] * len(df)
    df["source"] = "synthetic"      # labelled: never real news
    df["raw_tz_assumed"] = "UTC"
    df["time_precision"] = "ms"
    df["news_matched"] = False
    df["news_scope"] = "market_wide"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return out


def _friendly_hf_error(e: Exception) -> str:
    return ("Could not download the Hugging Face dataset.\n"
            f"  reason: {type(e).__name__}: {str(e)[:200]}\n"
            "  1) Create a free account and a READ token at https://huggingface.co/settings/tokens\n"
            "  2) Run:  huggingface-cli login   (paste the token in YOUR terminal, never into a chat)\n"
            f"  3) Open https://huggingface.co/datasets/{HF_REPO} while logged in and accept the terms (gated, automatic approval).\n"
            "  4) Re-run this command.")


def download_hf(subset: str) -> Path:
    """Download ONLY data/<subset>/*.parquet into storage/raw/news/hf. Needs `huggingface-cli login` + accepted terms."""
    try:
        from huggingface_hub import HfApi, get_token, snapshot_download
    except ImportError:
        raise SystemExit("huggingface_hub missing: pip install -r ai_models/requirements.txt")
    if not get_token():
        raise SystemExit("Not logged in to Hugging Face.\n" + _friendly_hf_error(RuntimeError("no token found")))
    try:
        HfApi().whoami()
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=HF_REPO, repo_type="dataset", allow_patterns=[f"data/{subset}/*.parquet"], local_dir=str(RAW_DIR))
    except Exception as e:                                   # gated / 401 / 403 / network
        raise SystemExit(_friendly_hf_error(e))
    shards = sorted((RAW_DIR / "data" / subset).glob("*.parquet"))
    if not shards:
        raise SystemExit(f"no parquet shards found under {RAW_DIR / 'data' / subset} (terms not accepted, or the subset name is wrong)")
    print(f"downloaded {len(shards)} shard(s), {sum(p.stat().st_size for p in shards) / 1e6:.1f} MB -> {RAW_DIR / 'data' / subset}")
    return RAW_DIR / "data" / subset


def _parse_extra(x) -> dict:
    if isinstance(x, dict):
        return x
    try:
        return json.loads(x) if isinstance(x, str) and x else {}
    except Exception:
        return {}


def _tickers(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        v = [t for t in v.replace(";", ",").split(",")]
    try:
        return [str(t).strip().upper() for t in v if str(t).strip()]
    except TypeError:
        return []


def prepare_hf(subset: str, out: Path, start: str | None, end: str | None, keep_day_level: bool = False, dedupe_min: int = 10) -> Path:
    """Shards -> news.parquet (prepared schema). Day-level rows are EXCLUDED by default (they have no intraday time)."""
    shards = sorted((RAW_DIR / "data" / subset).glob("*.parquet"))
    if not shards:
        raise SystemExit(f"no shards in {RAW_DIR / 'data' / subset}; run: python -m ai_models.data.download_news hf --subset {subset}")
    df = pd.concat([pd.read_parquet(p, columns=["date", "text", "extra_fields"]) for p in shards], ignore_index=True)
    n0 = len(df)
    ts = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df = df.assign(ts=ts).dropna(subset=["ts"])
    if start:
        df = df[df.ts >= pd.Timestamp(start, tz="UTC")]
    if end:
        df = df[df.ts < pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)]
    ex = df["extra_fields"].map(_parse_extra)
    prec = ex.map(lambda d: str(d.get("time_precision", "unknown")).lower())
    is_day = prec.str.contains("day|date", regex=True) | prec.isin(["d"])
    print(f"rows read {n0}, in window {len(df)}, time_precision values: {prec.value_counts().head(8).to_dict()}")
    df = df.assign(time_precision=prec.where(~is_day, "day"), tickers=ex.map(lambda d: _tickers(d.get("stocks", d.get("tickers")))),
                   source=ex.map(lambda d: str(d.get("publisher") or "yahoo_finance")))
    if not keep_day_level:
        print(f"excluding {int(is_day.sum())} day-level rows (no intraday time)")
        df = df[df.time_precision != "day"]
    head = df["text"].astype(str).str.strip().str.slice(0, 400)
    df = df.assign(headline=head).sort_values("ts")
    key = df.headline.str.lower().str.replace(r"\W+", " ", regex=True)
    prev = df.groupby(key)["ts"].diff()
    dup = prev.notna() & (prev < pd.Timedelta(minutes=dedupe_min))
    print(f"dropping {int(dup.sum())} duplicate headlines (same text within {dedupe_min} min)")
    df = df[~dup]
    res = pd.DataFrame({
        "news_id": [hashlib.md5(f"{t}{h}".encode()).hexdigest()[:16] for t, h in zip(df.ts.astype(str), df.headline)],
        "published_at_utc": df.ts.to_numpy(), "headline": df.headline.to_numpy(), "tickers": df.tickers.to_numpy(),
        "source": "yahoo_finance_felixdrinkall", "raw_tz_assumed": "UTC", "time_precision": df.time_precision.to_numpy(),
        "news_matched": False, "news_scope": "market_wide"})
    res["published_at_utc"] = pd.to_datetime(res["published_at_utc"], utc=True)
    res = res.drop_duplicates("news_id")
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out, index=False)
    print(f"wrote {len(res)} rows ({res.published_at_utc.min()} .. {res.published_at_utc.max()}) -> {out}")
    print("REMINDER: stock news, market-wide sentiment only (not ticker-matched to the crypto). Run `verify` to check the window.")
    return out


def verify(path: Path, start: str, end: str, min_per_day: int) -> int:
    """Per-day headline counts + hour-of-day histogram for [start, end]; returns 1 if any day has < min_per_day headlines."""
    if not path.exists():
        print(f"{path} not found; run download + prepare-hf first")
        return 2
    df = pd.read_parquet(path, columns=["published_at_utc", "time_precision"])
    ts = pd.to_datetime(df.published_at_utc, utc=True)
    days = date_range(start, end)
    per_day = ts.dt.strftime("%Y-%m-%d").value_counts()
    bad = []
    print(f"headlines per day, window {start}..{end} (need >= {min_per_day}/day):")
    for d in days:
        c = int(per_day.get(d, 0))
        flag = "" if c >= min_per_day else "   <-- TOO FEW"
        if c < min_per_day:
            bad.append(d)
        print(f"  {d}  {c:6d}{flag}")
    w = ts[(ts >= pd.Timestamp(start, tz="UTC")) & (ts < pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1))]
    print("hour-of-day (UTC) histogram in window:")
    h = w.dt.hour.value_counts().reindex(range(24), fill_value=0)
    mx = max(int(h.max()), 1)
    for hr, c in h.items():
        print(f"  {hr:02d}h {int(c):7d} {'#' * int(40 * c / mx)}")
    if bad:
        print(f"\nFAIL: {len(bad)} of {len(days)} days below {min_per_day} headlines (first: {bad[:5]}). The subset does NOT cover this window; "
              "shorten data.start/data.end in the config or set news.enabled=false.")
        return 1
    print(f"\nOK: all {len(days)} days have >= {min_per_day} headlines.")
    return 0

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hf", help="download the required HF subset (needs huggingface-cli login)")
    h.add_argument("--subset", default=SUBSET)
    h.add_argument("--start", default=None); h.add_argument("--end", default=None, help="if given, also runs prepare-hf for this window")
    p = sub.add_parser("prepare-hf", help="shards -> storage/news/news.parquet")
    p.add_argument("--subset", default=SUBSET); p.add_argument("--start", default=None); p.add_argument("--end", default=None)
    p.add_argument("--out", default=str(NEWS_PQ)); p.add_argument("--keep-day-level", action="store_true")
    v = sub.add_parser("verify", help="per-day counts + hour histogram; exit 1 if any day is too thin")
    v.add_argument("--start", default=None); v.add_argument("--end", default=None)
    v.add_argument("--news", default=str(NEWS_PQ)); v.add_argument("--min-per-day", type=int, default=MIN_PER_DAY)
    s = sub.add_parser("synthetic", help="SYNTHETIC placeholder headlines (smoke runs only)")
    s.add_argument("--start", default="2023-06-01"); s.add_argument("--end", default="2023-06-12")
    s.add_argument("--per-day", type=int, default=60); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default=str(STORAGE / "news/synthetic_news.parquet"))
    a = ap.parse_args()
    if a.cmd == "hf":
        download_hf(a.subset)
        if a.start and a.end:
            prepare_hf(a.subset, NEWS_PQ, a.start, a.end)
    elif a.cmd == "prepare-hf":
        prepare_hf(a.subset, Path(a.out), a.start, a.end, a.keep_day_level)
    elif a.cmd == "verify":
        from ai_models.common import load_config
        d = load_config([])["data"]
        sys.exit(verify(Path(a.news), a.start or d["start"], a.end or d["end"], a.min_per_day))
    else:
        print("[SYNTHETIC] wrote", synthetic(a.start, a.end, a.per_day, a.seed, Path(a.out)))


if __name__ == "__main__":
    main()

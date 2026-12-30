"""News datasets: Kaggle Benzinga (needs YOUR Kaggle token), Hugging Face notes, and a labelled SYNTHETIC generator for smoke runs.

Output schema (news.parquet, PROJECT_PLAN 3.6): news_id, published_at_utc (datetime64[ns, UTC]), headline, tickers, source,
raw_tz_assumed, time_precision, news_matched.

    # 1) Kaggle Benzinga analyst ratings (REPORTED: 71 MB, ~1.4 M rows, columns unnamed_0,title,date,stock). You must create
    #    ~/.kaggle/kaggle.json yourself (kaggle.com -> Settings -> API). Never paste the token into a chat.
    pip install kaggle
    python -m ai_models.data.download_news kaggle                 # downloads + unzips into storage/raw/news
    python -m ai_models.data.download_news prepare-benzinga --tz America/New_York   # inspect the audit hist first!
    # 2) Hugging Face (gated; accept the terms on the dataset page, then `huggingface-cli login`):
    #    huggingface-cli download Brianferrell787/financial-news-multisource --repo-type dataset --include "data/<one subset>/*" --local-dir storage/raw/news/hf
    #    It has explicit UTC dates and a time_precision flag; check the card licence (non-commercial research, REPORTED).
    # 3) SYNTHETIC placeholder headlines for smoke runs (labelled, unmatched to the instrument):
    python -m ai_models.data.download_news synthetic --start 2023-06-01 --end 2023-06-12 --out ai_models/storage/news/synthetic_news.parquet

PATH A caveat (plan 3.7): free headlines are equity/general finance from other years; they are NOT causally related to crypto
in 2023. News is a functional demo + placebo control, never evidence. Keep news_matched=false unless you built a matched feed.
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ai_models.common import STORAGE
from ai_models.data.replay import day_start_ms, date_range

KAGGLE_SLUG = "miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests"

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
    df["source"] = "synthetic"
    df["raw_tz_assumed"] = "UTC"
    df["time_precision"] = "ms"
    df["news_matched"] = False
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return out


def prepare_benzinga(src: Path, out: Path, tz: str) -> Path:
    df = pd.read_csv(src)
    print("first rows:\n", df.head(5).to_string())
    ts = pd.to_datetime(df["date"], errors="coerce", utc=False)
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
    ts = ts.dt.tz_convert("UTC")
    hist = ts.dt.hour.value_counts().sort_index()
    print("hour-of-day (UTC) histogram (analyst ratings should spike just before the US open; verify before trusting tz):\n", hist.to_string())
    title = df["title"].astype(str)
    out_df = pd.DataFrame({
        "news_id": [hashlib.md5(f"{t}{s}{x}".encode()).hexdigest()[:16] for t, s, x in zip(title, df["stock"].astype(str), ts.astype(str))],
        "published_at_utc": ts, "headline": title, "tickers": [[s] for s in df["stock"].astype(str)],
        "source": "benzinga", "raw_tz_assumed": tz,
        "time_precision": np.where((ts.dt.hour == 0) & (ts.dt.minute == 0), "day", "second"), "news_matched": False})
    out_df = out_df.dropna(subset=["published_at_utc"])
    key = out_df.headline.str.lower().str.replace(r"\W+", " ", regex=True)
    out_df = out_df[~(key.duplicated())]                   # dedupe on normalised headline
    out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out, index=False)
    print(f"wrote {len(out_df)} rows -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("kaggle")
    p = sub.add_parser("prepare-benzinga")
    p.add_argument("--src", default=str(STORAGE / "raw/news/analyst_ratings_processed.csv"))
    p.add_argument("--out", default=str(STORAGE / "news/benzinga.parquet"))
    p.add_argument("--tz", default="America/New_York", help="UNVERIFIED assumption; recorded in raw_tz_assumed")
    s = sub.add_parser("synthetic")
    s.add_argument("--start", default="2023-06-01"); s.add_argument("--end", default="2023-06-12")
    s.add_argument("--per-day", type=int, default=60); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default=str(STORAGE / "news/synthetic_news.parquet"))
    a = ap.parse_args()
    if a.cmd == "kaggle":
        dest = STORAGE / "raw/news"
        dest.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["kaggle", "datasets", "download", "-d", KAGGLE_SLUG, "-p", str(dest), "--unzip"])
        sys.exit(r.returncode)
    elif a.cmd == "prepare-benzinga":
        prepare_benzinga(Path(a.src), Path(a.out), a.tz)
    else:
        print("[SYNTHETIC] wrote", synthetic(a.start, a.end, a.per_day, a.seed, Path(a.out)))


if __name__ == "__main__":
    main()

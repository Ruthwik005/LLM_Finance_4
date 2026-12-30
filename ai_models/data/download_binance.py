"""Download Binance USD-M futures daily archives (bookTicker + aggTrades) with resume and SHA-256 verification.

Source (free, no key): https://data.binance.vision/data/futures/um/daily/<kind>/<SYM>/<SYM>-<kind>-<YYYY-MM-DD>.zip
Verified range (PROJECT_PLAN 3.2): BTCUSDT bookTicker 2023-05-16 .. 2024-03-30 (the archive stopped after that).
NOTE: use aggTrades, NOT trades. Check availability first with --list.

    python -m ai_models.data.download_binance --symbol BTCUSDT --start 2023-06-01 --end 2023-06-01
    python -m ai_models.data.download_binance --symbol BTCUSDT --start 2023-06-01 --end 2023-07-30 --kinds bookTicker,aggTrades
    python -m ai_models.data.download_binance --symbol ETHUSDT --list     # first keys available in the archive

Re-running skips verified files and resumes partial `.part` downloads (HTTP Range). Missing days are logged to missing.log.
Check the Binance public-data terms before redistributing; treat as research / non-commercial, attribute Binance.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
from pathlib import Path

import requests

from ai_models.common import STORAGE
from ai_models.data.replay import date_range

BASE = "https://data.binance.vision/data/futures/um/daily"
LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch_checksum(url: str, session: requests.Session) -> str | None:
    r = session.get(url + ".CHECKSUM", timeout=30)
    if r.status_code != 200:
        return None
    m = re.match(r"\s*([0-9a-fA-F]{64})\s+", r.text)   # format: "<sha256>  <filename>"
    return m.group(1).lower() if m else None


def download(url: str, dest: Path, session: requests.Session, retries: int = 5) -> str:
    """Returns 'ok' | 'cached' | 'missing' | 'failed'."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    want = fetch_checksum(url, session)
    if dest.exists() and want and sha256_file(dest) == want:
        return "cached"
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            pos = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={pos}-"} if pos else {}
            with session.get(url, stream=True, headers=headers, timeout=60) as r:
                if r.status_code == 404:
                    return "missing"
                if r.status_code == 416:      # already complete
                    pass
                elif r.status_code in (200, 206):
                    mode = "ab" if (r.status_code == 206 and pos) else "wb"
                    with open(part, mode) as fh:
                        for chunk in r.iter_content(1 << 20):
                            fh.write(chunk)
                else:
                    raise RuntimeError(f"HTTP {r.status_code}")
            if want and sha256_file(part) != want:
                part.unlink(missing_ok=True)
                raise RuntimeError("checksum mismatch, restarting")
            part.replace(dest)
            return "ok"
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt + 1}/{retries} for {dest.name}: {e}", file=sys.stderr)
            time.sleep(min(30, 2 ** attempt))
    return "failed"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--start", default="2023-06-01")
    ap.add_argument("--end", default="2023-06-01")
    ap.add_argument("--kinds", default="bookTicker,aggTrades")
    ap.add_argument("--out", default=str(STORAGE / "raw/binance/um"))
    ap.add_argument("--list", action="store_true", help="list the first archive keys for the symbol and exit")
    a = ap.parse_args()
    s = requests.Session()
    if a.list:
        for kind in a.kinds.split(","):
            r = s.get(LIST_URL, params={"prefix": f"data/futures/um/daily/{kind}/{a.symbol}/", "max-keys": 3}, timeout=30)
            print(kind, re.findall(r"<Key>([^<]*)</Key>", r.text))
        return
    out = Path(a.out)
    missing = out / "missing.log"
    failed = 0
    for d in date_range(a.start, a.end):
        for kind in a.kinds.split(","):
            url = f"{BASE}/{kind}/{a.symbol}/{a.symbol}-{kind}-{d}.zip"
            res = download(url, out / kind / a.symbol / f"{a.symbol}-{kind}-{d}.zip", s)
            print(f"{kind:10s} {a.symbol} {d}: {res}")
            if res == "missing":
                missing.parent.mkdir(parents=True, exist_ok=True)
                with open(missing, "a") as fh:
                    fh.write(f"MISSING {a.symbol} {kind} {d}\n")
            elif res == "failed":
                failed += 1
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

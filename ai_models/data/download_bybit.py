"""Download Bybit linear-perp (USDT) historical order book (ob500) + trades, daily files, free, no key.

Book  : https://quote-saver.bycsi.com/orderbook/linear/<SYM>/<YYYY-MM-DD>_<SYM>_ob500.data.zip   (2023-01-18 .. 2025-08-20; ob200 does NOT exist in 2023)
Trades: https://public.bybit.com/trading/<SYM>/<SYM><YYYY-MM-DD>.csv.gz

    python -m ai_models.data.download_bybit --symbol BTCUSDT --start 2023-06-01 --end 2023-06-22
    python -m ai_models.data.download_bybit --symbol BTCUSDT --start 2023-06-01 --end 2023-06-22 --check   # HEAD only: availability + sizes
    python -m ai_models.data.download_bybit --symbol BTCUSDT --start 2023-06-15 --end 2023-06-15 --kinds book

Resumable (HTTP Range on a `.part` file; re-running skips verified days). No checksums are published, so integrity is:
Content-Length equality, zip / gzip CRC test, MD5 vs ETag when the ETag is a plain 32-hex MD5, and a `<file>.ok` sidecar
(json: size, sha256, etag, md5_verified). Missing days (HTTP 404) are logged to missing.log and are not an error.
Check Bybit's terms before redistributing; research use only.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import requests

from ai_models.common import STORAGE
from ai_models.data.replay import date_range

BOOK_URL = "https://quote-saver.bycsi.com/orderbook/linear/{sym}/{d}_{sym}_ob500.data.zip"
TRADE_URL = "https://public.bybit.com/trading/{sym}/{sym}{d}.csv.gz"
DEFAULT_RAW = STORAGE / "raw/bybit"


def book_path(raw: Path, sym: str, d: str) -> Path:
    return Path(raw) / "book" / sym / f"{d}_{sym}_ob500.data.zip"


def trade_path(raw: Path, sym: str, d: str) -> Path:
    return Path(raw) / "trades" / sym / f"{sym}{d}.csv.gz"


def _urls(kind: str, sym: str, d: str) -> tuple[str, Path | None]:
    return (BOOK_URL if kind == "book" else TRADE_URL).format(sym=sym, d=d), None


def _hash_file(p: Path) -> tuple[str, str]:
    s, m = hashlib.sha256(), hashlib.md5()  # noqa: S324 - integrity only, compared to the S3 ETag
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            s.update(b)
            m.update(b)
    return s.hexdigest(), m.hexdigest()


def _crc_test(p: Path, kind: str) -> str | None:
    """Returns an error string or None. zip: testzip() (CRC of every member); gzip: read to EOF (CRC + length trailer)."""
    try:
        if kind == "book":
            with zipfile.ZipFile(p) as z:
                bad = z.testzip()
                if bad:
                    return f"zip CRC failure in {bad}"
        else:
            with gzip.open(p, "rb") as fh:
                while fh.read(1 << 22):
                    pass
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    return None


def _plain_md5(etag: str | None) -> str | None:
    e = (etag or "").strip('"')
    return e.lower() if re.fullmatch(r"[0-9a-fA-F]{32}", e) else None


def _sidecar(p: Path) -> Path:
    return p.with_suffix(p.suffix + ".ok")


def verify_local(p: Path, kind: str, size: int | None = None, etag: str | None = None) -> tuple[bool, str]:
    """Full local verification (size if known, CRC, MD5 vs plain ETag). Writes the .ok sidecar on success."""
    if not p.exists():
        return False, "missing"
    if size is not None and p.stat().st_size != size:
        return False, f"size {p.stat().st_size} != Content-Length {size}"
    err = _crc_test(p, kind)
    if err:
        return False, err
    sha, md5 = _hash_file(p)
    want = _plain_md5(etag)
    if want and want != md5:
        return False, f"md5 {md5} != ETag {want}"
    _sidecar(p).write_text(json.dumps({"size": p.stat().st_size, "sha256": sha, "etag": etag, "md5_verified": bool(want)}))
    return True, "ok"


def is_verified(p: Path) -> bool:
    """Cheap check used by --check/skip: sidecar exists and the size still matches."""
    sc = _sidecar(p)
    if not (p.exists() and sc.exists()):
        return False
    try:
        return json.loads(sc.read_text())["size"] == p.stat().st_size
    except Exception:  # noqa: BLE001
        return False


def head(url: str, s: requests.Session) -> tuple[int, int | None, str | None]:
    r = s.head(url, timeout=30, allow_redirects=True)
    cl = r.headers.get("Content-Length")
    return r.status_code, int(cl) if cl else None, r.headers.get("ETag")


def download(url: str, dest: Path, kind: str, s: requests.Session, retries: int = 5) -> str:
    """Returns 'ok' | 'cached' | 'missing' | 'failed'."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        code, size, etag = head(url, s)
    except requests.RequestException as e:
        print(f"  HEAD failed for {dest.name}: {e}", file=sys.stderr)
        code, size, etag = 0, None, None
    if code == 404:
        return "missing"
    if is_verified(dest) and (size is None or dest.stat().st_size == size):
        return "cached"
    if dest.exists() and not is_verified(dest):
        ok, _ = verify_local(dest, kind, size, etag)        # complete file from an earlier interrupted run
        if ok:
            return "cached"
        dest.unlink()
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            pos = part.stat().st_size if part.exists() else 0
            if size is not None and pos > size:
                part.unlink(); pos = 0
            if size is not None and pos == size:
                pass                                        # fully downloaded, only verification left
            else:
                headers = {"Range": f"bytes={pos}-"} if pos else {}
                with s.get(url, stream=True, headers=headers, timeout=60) as r:
                    if r.status_code == 404:
                        return "missing"
                    if r.status_code == 416:
                        part.unlink(missing_ok=True); raise RuntimeError("416, restarting")
                    if r.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {r.status_code}")
                    if r.status_code == 200 and pos:        # server ignored Range -> restart
                        pos = 0
                    with open(part, "ab" if pos else "wb") as fh:
                        for chunk in r.iter_content(1 << 20):
                            fh.write(chunk)
            ok, why = verify_local(part, kind, size, etag)
            if not ok:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"integrity check failed: {why}")
            sc = _sidecar(part)
            part.replace(dest)
            sc.replace(_sidecar(dest))
            return "ok"
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt + 1}/{retries} for {dest.name}: {e}", file=sys.stderr)
            time.sleep(min(30, 2 ** attempt))
    return "failed"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="BTCUSDT", help="one symbol or a comma list")
    ap.add_argument("--start", default="2023-06-01")
    ap.add_argument("--end", default="2023-06-01")
    ap.add_argument("--kinds", default="book,trades", help="book,trades")
    ap.add_argument("--out", default=str(DEFAULT_RAW))
    ap.add_argument("--check", action="store_true", help="HEAD only: report availability, size, ETag and local status; download nothing")
    a = ap.parse_args()
    out = Path(a.out)
    s = requests.Session()
    failed = n_missing = 0
    total = 0
    for sym in a.symbol.split(","):
        for d in date_range(a.start, a.end):
            for kind in a.kinds.split(","):
                url, _ = _urls(kind, sym, d)
                dest = (book_path if kind == "book" else trade_path)(out, sym, d)
                if a.check:
                    code, size, etag = head(url, s)
                    loc = "verified-local" if is_verified(dest) else ("partial-local" if dest.exists() or dest.with_suffix(dest.suffix + ".part").exists() else "not-local")
                    print(f"{kind:6s} {sym} {d}: HTTP {code} size={(size or 0) / 1e6:.1f}MB etag={etag} {loc}")
                    total += size or 0
                    n_missing += code == 404
                    failed += code not in (200, 404)
                    continue
                res = download(url, dest, kind, s)
                print(f"{kind:6s} {sym} {d}: {res}")
                if res == "missing":
                    n_missing += 1
                    out.mkdir(parents=True, exist_ok=True)
                    with open(out / "missing.log", "a") as fh:
                        fh.write(f"MISSING {sym} {kind} {d}\n")
                elif res == "failed":
                    failed += 1
    if a.check:
        print(f"check: total {total / 1e9:.2f} GB, missing={n_missing}, errors={failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

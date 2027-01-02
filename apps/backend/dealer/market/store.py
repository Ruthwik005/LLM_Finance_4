"""Replay market data store: sessions (days) of a regular 500 ms book grid per symbol + trade prints.

Everything the API exposes is clamped to the replay cursor (index into the session grid).
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
from ..config import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
from ai_models.quoteo_train import FEATURE_NAMES as MODEL_NAMES, compute_features
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..instruments import INSTRUMENTS
from .demo import PREROLL_STEPS, STEP_MS, make_demo_data

log = logging.getLogger("dealer.store")

FEATURE_NAMES = ["spread_bp", "imbalance", "micro_minus_mid_bp", "ret_10s_bp", "ret_1m_bp", "ret_5m_bp",
                 "vol_1m_bp", "flow_imbalance_10s"]


@dataclass
class SymData:
    bid: np.ndarray
    ask: np.ndarray
    bq: np.ndarray
    aq: np.ndarray
    mid: np.ndarray
    tt: np.ndarray      # trade hist ts
    tp: np.ndarray
    tq: np.ndarray
    tside: np.ndarray   # +1 buy aggressor, -1 sell
    cumvol: np.ndarray
    cmax: np.ndarray
    cmin: np.ndarray
    feats: np.ndarray   # n x len(FEATURE_NAMES)
    xfeat: np.ndarray | None = None   # n x F ai_models training features (exact parity with the model's window) or None
    xnames: list[str] | None = None   # the FEATURE_NAMES the xfeat columns follow (schema of the training code)
    degraded: str | None = None       # reason the training-parity window is unavailable (model must not be fed)
    levels: dict[str, np.ndarray] | None = None   # optional book levels 1-5 (bid_px1..5, bid_qty1..5, ask_px1..5, ask_qty1..5)


@dataclass
class Session:
    pos: int
    label: str
    t0: int
    n: int
    data: dict[str, SymData] = field(default_factory=dict)


def _ret(mid: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros_like(mid)
    out[k:] = (mid[k:] / mid[:-k] - 1.0) * 1e4
    return np.nan_to_num(out)


def _build_sym(book: pd.DataFrame, trades: pd.DataFrame | None, t0: int, n: int) -> SymData:
    times = book["ts_ms"].to_numpy()
    if (times.dtype.kind != "i" or times[0] <= 0 or np.any(times % STEP_MS)
            or np.any(np.diff(times) <= 0)):
        raise ValueError("invalid book timestamps")
    idx = ((book["ts_ms"].to_numpy() - t0) // STEP_MS).astype(int)
    ok = (idx >= 0) & (idx < n)

    def grid(col):
        a = np.full(n, np.nan)
        a[idx[ok]] = book[col].to_numpy()[ok]
        return a
    bid, ask, bq, aq = grid("bid"), grid("ask"), grid("bid_qty"), grid("ask_qty")
    extra = {c: grid(c) for c in _LVL_COLS if c in book.columns}
    invalid = ~np.isfinite([bid, ask, bq, aq]).all(axis=0) | (bid <= 0) | (ask <= bid) | (bq <= 0) | (aq <= 0)
    if "gap_flag" in book:
        invalid |= grid("gap_flag") != 0
        if "stale_ms" in book:
            invalid |= grid("stale_ms") > 0
        if len(extra) != len(_LVL_COLS):
            raise ValueError("incomplete book schema")
        for side, first, sign in (("bid", bid, -1), ("ask", ask, 1)):
            prev = first
            for k in range(2, 6):
                px, qty = extra[f"{side}_px{k}"], extra[f"{side}_qty{k}"]
                invalid |= ~np.isfinite(px + qty) | (qty <= 0) | (px <= 0) | ((px - prev)*sign <= 0)
                prev = px
    bid[invalid] = ask[invalid] = np.nan
    mid = (bid + ask) / 2.0
    if trades is not None and len(trades):
        tt = trades["ts_ms"].to_numpy().astype("int64")
        tp = trades["price"].to_numpy().astype(float)
        tq = trades["qty"].to_numpy().astype(float)
        ts = np.where(trades["side"].to_numpy() == "buy", 1, -1).astype(np.int8)
        order = np.argsort(tt, kind="stable")
        tt, tp, tq, ts = tt[order], tp[order], tq[order], ts[order]
    else:
        tt = np.zeros(0, "int64"); tp = np.zeros(0); tq = np.zeros(0); ts = np.zeros(0, np.int8)
    cumvol = np.concatenate([[0.0], np.cumsum(tq)])
    cmax = np.fmax.accumulate(np.where(np.isnan(mid), -np.inf, mid))
    cmin = np.fmin.accumulate(np.where(np.isnan(mid), np.inf, mid))
    # features
    midf = pd.Series(mid).ffill().to_numpy()
    spread_bp = np.nan_to_num((ask - bid) / midf * 1e4)
    imb = np.nan_to_num((bq - aq) / np.where((bq + aq) == 0, 1, bq + aq))
    micro = np.nan_to_num(((bid * aq + ask * bq) / np.where((bq + aq) == 0, 1, bq + aq) - midf) / midf * 1e4)
    r1 = np.zeros(n)
    r1[1:] = np.diff(midf) / midf[:-1] * 1e4
    vol1m = pd.Series(r1).rolling(120, min_periods=10).std().fillna(0).to_numpy() * np.sqrt(120)
    flow = np.zeros(n)
    if len(tt):
        ti = np.clip(((tt - t0) // STEP_MS).astype(int), 0, n - 1)
        np.add.at(flow, ti, tq * ts)
        tot = np.zeros(n); np.add.at(tot, ti, tq)
        cf, ct = np.cumsum(flow), np.cumsum(tot)
        k = 20
        fs = cf.copy(); fs[k:] -= cf[:-k]
        tsum = ct.copy(); tsum[k:] -= ct[:-k]
        flow10 = np.where(tsum > 0, fs / np.where(tsum == 0, 1, tsum), 0.0)
    else:
        flow10 = np.zeros(n)
    feats = np.column_stack([spread_bp, imb, micro, _ret(midf, 20), _ret(midf, 120), _ret(midf, 600), vol1m, flow10])
    xf, xnames, why = _train_features(book, idx, invalid)
    levels = extra if len(extra) == len(_LVL_COLS) else None
    return SymData(bid, ask, bq, aq, mid, tt, tp, tq, ts, cumvol, cmax, cmin, feats, xf, xnames, why, levels)


_LVL_COLS = [f"{side}_{kind}{k}" for side in ("bid", "ask") for kind in ("px", "qty") for k in range(2, 6)]
_BANDS = {"05bp": 0.5, "1bp": 1.0, "2bp": 2.0, "5bp": 5.0}


def _train_features(book, idx, invalid):
    """Consume the converter's canonical bucket columns, including event OFI."""
    df = book.rename(columns={"bid": "bid_px", "ask": "ask_px"})
    required = [*_LVL_COLS, "ofi_l1", "ofi_l5", "n_quote_updates", "last_px", "trade_n",
                "trade_vol", "trade_buy_vol", "trade_sell_vol", "microprice", "mid", "spread",
                *[f"{side}_dep_{band}" for side in ("bid", "ask") for band in _BANDS]]
    missing = set(required + ["gap_flag"]) - set(df)
    if missing:
        return None, None, "missing training columns: " + ", ".join(sorted(missing))
    if not np.isfinite(df[required].to_numpy(dtype=float)[~invalid[idx]]).all():
        return None, None, "non-finite market input"
    x = np.full((len(invalid), len(MODEL_NAMES)), np.nan, dtype=np.float32)
    good = np.flatnonzero(~invalid[idx])
    for segment in np.split(good, np.flatnonzero(np.diff(idx[good]) != 1) + 1):
        if len(segment) <= 1200:
            continue
        values, valid = compute_features(df.iloc[segment], 1200)
        x[idx[segment[valid]]] = values[valid]
    return x, list(MODEL_NAMES), None


_HEAD = {
    "positive": ["{n} sees steady inflows as traders turn constructive", "Analysts lift near-term outlook for {n}",
                 "{n} volumes pick up alongside a broad risk-on tone"],
    "negative": ["{n} slips as traders trim risk", "Cautious tone weighs on {n} after a sharp move",
                 "Large sell orders pressure {n} in thin liquidity"],
    "neutral": ["{n} trades in a narrow range ahead of data", "Desk note: {n} liquidity steady, spreads unchanged",
                "{n} consolidates as volatility cools"],
}


class MarketDataProvider:
    """Common session grid and quote/read interface. Only the writer advances the cursor."""
    streaming = False

    def health(self):
        return {"mode": "demo" if self.synthetic else "replay", "healthy": True,
                "status": "local", "synchronised": True, "gaps": 0, "reconnects": 0}

    def prepare(self, engine):
        return True

    def start(self):
        pass

    async def stop(self):
        pass


    # ---- time --------------------------------------------------------
    def hist_ts(self, sess: Session, i: int) -> int:
        return sess.t0 + i * STEP_MS

    # ---- row queries -------------------------------------------------
    def row(self, sess: Session, sym: str, i: int):
        sd = sess.data.get(sym)
        if sd is None or i < 0 or i >= sess.n:
            return None
        b, a = sd.bid[i], sd.ask[i]
        if np.isnan(b) or np.isnan(a) or a <= b:
            return None
        return float(b), float(a), float(sd.bq[i]), float(sd.aq[i])

    def data_age_ms(self, sess: Session, sym: str, i: int) -> int:
        sd = sess.data.get(sym)
        if sd is None:
            return 10**9
        j = i
        while j >= max(0, i - 200) and np.isnan(sd.bid[j]):
            j -= 1
        if j < max(0, i - 200):
            return 10**9
        return (i - j) * STEP_MS

    def mid_at(self, sess: Session, sym: str, i: int) -> float | None:
        sd = sess.data.get(sym)
        if sd is None or i < 0 or i >= sess.n or np.isnan(sd.mid[i]):
            return None
        return float(sd.mid[i])

    def ltp(self, sess: Session, sym: str, i: int) -> float | None:
        sd = sess.data.get(sym)
        if sd is None:
            return None
        k = int(np.searchsorted(sd.tt, sess.t0 + i * STEP_MS + STEP_MS, "left")) - 1
        if k >= 0:
            return float(sd.tp[k])
        return self.mid_at(sess, sym, i)

    def stats(self, sess: Session, sym: str, i: int) -> dict:
        sd = sess.data[sym]
        k = int(np.searchsorted(sd.tt, sess.t0 + i * STEP_MS + STEP_MS, "left"))
        if not np.isfinite(sd.cmax[i]) or not np.isfinite(sd.mid[i]):
            return None
        return {"day_high": float(sd.cmax[i]), "day_low": float(sd.cmin[i]), "volume": float(sd.cumvol[k]),
                "prev_close": float(sd.mid[0]) if not np.isnan(sd.mid[0]) else float(sd.mid[i])}

    def trades(self, sess: Session, sym: str, i: int, sess_no: int, limit: int):
        if sym not in sess.data:
            return []
        sd = sess.data[sym]
        k = int(np.searchsorted(sd.tt, sess.t0 + i * STEP_MS + STEP_MS, "left"))
        lo = max(0, k - limit)
        out = []
        for j in range(k - 1, lo - 1, -1):
            disp = int(sd.tt[j]) - (0 if self.synthetic else STEP_MS - 1)
            out.append({"t_ms": disp, "price": float(sd.tp[j]), "qty": float(sd.tq[j]),
                        "side": "buy" if sd.tside[j] > 0 else "sell"})
        return out

    def candles(self, sess: Session, sym: str, i: int, sess_no: int, tf_s: int, limit: int):
        if sym not in sess.data:
            return []
        sd = sess.data[sym]
        hi = i + 1
        mid = sd.mid[:hi]
        disp = sess.t0 + np.arange(hi) * STEP_MS
        valid = ~np.isnan(mid)
        mid, disp = mid[valid], disp[valid]
        if not len(mid):
            return []
        key = disp // (tf_s * 1000)
        starts = np.concatenate([[0], np.flatnonzero(np.diff(key)) + 1])
        ends = np.concatenate([starts[1:], [len(mid)]])
        # volume from trades
        tkey = (sd.tt - (0 if self.synthetic else STEP_MS - 1)) // (tf_s * 1000)
        k = int(np.searchsorted(sd.tt, sess.t0 + i * STEP_MS + STEP_MS, "left"))
        vols = {}
        if k:
            uk, inv = np.unique(tkey[:k], return_inverse=True)
            sums = np.bincount(inv, weights=sd.tq[:k])
            vols = dict(zip(uk.tolist(), sums.tolist()))
        out = []
        for s_, e_ in list(zip(starts, ends))[-limit:]:
            seg = mid[s_:e_]
            kk = int(key[s_])
            out.append({"t": int(kk * tf_s), "o": float(seg[0]), "h": float(seg.max()), "l": float(seg.min()),
                        "c": float(seg[-1]), "v": float(vols.get(kk, 0.0))})
        return out

    def window_degraded(self, sess: Session, sym: str) -> str | None:
        """Reason the training-parity model window is unavailable for this symbol/session, else None."""
        sd = sess.data.get(sym)
        return "no data" if sd is None else sd.degraded

    def model_window(self, sess: Session, sym: str, i: int, window: int):
        """(feature_names, rows) for the model's `window` input: the F training features (len(FEATURE_NAMES)).
        Raises if degraded; callers must check window_degraded() first (never silently fall back to 8 features)."""
        sd = sess.data[sym]
        if sd.xfeat is None:
            raise RuntimeError(f"model window degraded: {sd.degraded}")
        lo = max(0, i - window + 1)
        return list(sd.xnames), sd.xfeat[lo:i + 1]

    def features(self, sess: Session, sym: str, i: int, window: int = 0):
        sd = sess.data[sym]
        f = sd.feats[i]
        if window:
            lo = max(0, i - window + 1)
            return f, sd.feats[lo:i + 1]
        return f, None

    # ---- news (illustrative, deterministic) --------------------------
    def news_items(self, sess: Session, sym: str, sess_no: int):
        if not self.synthetic:
            return []
        key = f"{sess.label}:{sym}"
        rng = np.random.default_rng(int(hashlib.sha1(key.encode()).hexdigest()[:8], 16))
        out = []
        idx = PREROLL_STEPS - 600
        k = 0
        name = INSTRUMENTS[sym].name
        while idx < sess.n:
            r = rng.random()
            label = "positive" if r < 0.34 else ("negative" if r < 0.68 else "neutral")
            score = float(np.round(rng.uniform(0.15, 0.9) * (1 if label == "positive" else -1 if label == "negative" else 0.1), 2))
            head = _HEAD[label][int(rng.integers(0, 3))].format(n=name)
            out.append({"id": f"{sym}-{sess.pos}-{k}", "idx": int(idx), "headline": head, "source": "Illustrative Wire",
                        "label": label, "score": score})
            idx += int(rng.integers(800, 2400))
            k += 1
        return out


class ReplayStore(MarketDataProvider):
    def __init__(self, replay_dir: Path):
        self.dir = replay_dir
        self.sessions: list[Session] = []
        self.synthetic = True
        self.venue = ""
        self.fingerprint = ""
        self.load()

    # ---- loading -----------------------------------------------------
    def load(self) -> None:
        if not list(self.dir.glob("*_20*.parquet")):
            log.warning("no replay data in %s: generating SYNTHETIC demo data", self.dir)
            make_demo_data(self.dir)
        man = {}
        mf = self.dir / "manifest.json"
        if mf.exists():
            man = json.loads(mf.read_text())
        self.synthetic = bool(man.get("synthetic", True))
        venues = {f.get("venue") for f in (man.get("files") or []) if isinstance(f, dict)}
        self.venue = venues.pop() if len(venues) == 1 else ("mixed" if venues else "")
        listed = ({(f if isinstance(f, str) else f"{f['symbol']}_{f['date']}.parquet") for f in man["files"] if isinstance(f, str) or self.synthetic or not f.get("synthetic")}
                  if man.get("files") is not None else None)     # manifest lists the real files: stale synthetic ones are ignored
        by_date: dict[str, dict[str, Path]] = {}
        for p in sorted(self.dir.glob("*.parquet")):
            if listed is not None and p.name not in listed:
                continue
            m = re.match(r"^([A-Z]+)_(\d{4}-\d{2}-\d{2})\.parquet$", p.name)
            if m and m.group(1) in INSTRUMENTS:
                by_date.setdefault(m.group(2), {})[m.group(1)] = p
        self.sessions = []
        h = hashlib.sha1()
        for date in sorted(by_date):
            frames = {}
            for sym, p in by_date[date].items():
                df = pd.read_parquet(p)
                tp = self.dir / f"{sym}_{date}_trades.parquet"
                tr = pd.read_parquet(tp) if tp.exists() else None
                frames[sym] = (df, tr)
                h.update(f"{p.name}:{len(df)}".encode())
            t0 = min(int(df["ts_ms"].iloc[0]) for df, _ in frames.values())
            n = max(int((df["ts_ms"].iloc[-1] - t0) // STEP_MS) + 1 for df, _ in frames.values())
            if n <= PREROLL_STEPS + 200:
                log.warning("session %s too short (%s steps), skipped", date, n)
                continue
            s = Session(len(self.sessions), date, t0, n)
            for sym, (df, tr) in frames.items():
                if not self.synthetic and not set(_LVL_COLS).issubset(df.columns):
                    raise ValueError("historical replay requires five levels")
                s.data[sym] = _build_sym(df, tr, t0, n)
            self.sessions.append(s)
        self.fingerprint = h.hexdigest()[:12]
        if not self.sessions:
            raise RuntimeError(f"no usable replay sessions in {self.dir}")
        log.info("replay store: %d sessions, synthetic=%s", len(self.sessions), self.synthetic)

    @property
    def source_label(self) -> str:
        """Honest, human label of where the replayed book comes from (never claims synthetic data is real)."""
        if self.synthetic:
            return "synthetic demo data"
        return "Historical Bybit replay" if self.venue == "bybit" else "Historical replay"

    @property
    def preroll(self) -> int:
        return PREROLL_STEPS

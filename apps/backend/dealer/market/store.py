"""Replay market data store: sessions (days) of a regular 500 ms book grid per symbol + trade prints.

Everything the API exposes is clamped to the replay cursor (index into the session grid).
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..instruments import INSTRUMENTS
from .demo import PREROLL_STEPS, STEP_MS, make_demo_data

log = logging.getLogger("dealer.store")

DISPLAY_OPEN_MS = int(pd.Timestamp("2025-01-06 09:30:00", tz="UTC").timestamp() * 1000)
DAY_MS = 86_400_000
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
    idx = ((book["ts_ms"].to_numpy() - t0) // STEP_MS).astype(int)
    ok = (idx >= 0) & (idx < n)

    def grid(col):
        a = np.full(n, np.nan)
        a[idx[ok]] = book[col].to_numpy()[ok]
        return a
    bid, ask, bq, aq = grid("bid"), grid("ask"), grid("bid_qty"), grid("ask_qty")
    extra = {c: grid(c) for c in _EXTRA_COLS if c in book.columns}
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
    midf = pd.Series(mid).ffill().bfill().to_numpy()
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
    xf, xnames, why = _train_features(bid, ask, bq, aq, mid, midf, tt, tp, tq, ts, t0, n, extra)
    levels = {k: v for k, v in extra.items() if re.match(r"^(bid|ask)_(px|qty)[2-5]$", k)} or None
    return SymData(bid, ask, bq, aq, mid, tt, tp, tq, ts, cumvol, cmax, cmin, feats, xf, xnames, why, levels)


_LVL_COLS = [f"{side}_{kind}{k}" for side in ("bid", "ask") for kind in ("px", "qty") for k in range(2, 6)]
_BANDS = {"05bp": 0.5, "1bp": 1.0, "2bp": 2.0, "5bp": 5.0}
_EXTRA_COLS = (_LVL_COLS + ["ofi_l1", "ofi_l5", "ofi_1", "ofi_5", "n_quote_updates"]
               + [f"{s_}_dep_{b}" for s_ in ("bid", "ask") for b in _BANDS])


def _ofi_level(bp, bq_, ap, aq_):
    """Cont et al. order-flow imbalance of one book level per step (forward-filled inputs)."""
    e = np.zeros(len(bp))
    pb, qb, pa, qa = bp[1:], bq_[1:], ap[1:], aq_[1:]
    ob, oqb, oa, oqa = bp[:-1], bq_[:-1], ap[:-1], aq_[:-1]
    e[1:] = (np.where(pb >= ob, qb, 0.0) - np.where(pb <= ob, oqb, 0.0)
             - np.where(pa <= oa, qa, 0.0) + np.where(pa >= oa, oqa, 0.0))
    return e


def _train_features(bid, ask, bq, aq, mid, midf, tt, tp, tq, ts, t0: int, n: int, extra: dict | None = None):
    """The ai_models training features (same code path as training: shared compute_features, schema FEATURE_NAMES).
    Returns (X, names, None) or (None, None, reason). A non-None reason means DEGRADED: the model must not be served
    from a mean-filled or reduced window; the engine falls back to the rule quoter and exposes the reason."""
    extra = extra or {}
    try:
        import sys
        from ..config import REPO_ROOT
        if str(REPO_ROOT) not in sys.path:
            sys.path.append(str(REPO_ROOT))
        from ai_models.common import FEATURE_NAMES as AI_NAMES
        from ai_models.features.builder import compute_features
    except Exception as e:  # noqa: BLE001
        return None, None, f"ai_models not importable ({e})"
    try:
        f = lambda x: pd.Series(x).ffill().bfill().to_numpy(np.float64)  # noqa: E731
        b, a, bqf, aqf = f(bid), f(ask), f(bq), f(aq)
        tot = np.where(bqf + aqf == 0, 1.0, bqf + aqf)
        buy, sell, cnt = np.zeros(n), np.zeros(n), np.zeros(n)
        last = midf.copy()
        if len(tt):
            ti = np.clip(((tt - t0) // STEP_MS).astype(int), 0, n - 1)
            np.add.at(buy, ti, np.where(ts > 0, tq, 0.0))
            np.add.at(sell, ti, np.where(ts < 0, tq, 0.0))
            np.add.at(cnt, ti, 1.0)
            lp = np.full(n, np.nan)
            lp[ti] = tp                                       # later prints in a bucket overwrite earlier ones
            last = pd.Series(lp).ffill().fillna(pd.Series(midf)).to_numpy()
        cols = {"ts_ms": t0 + np.arange(n, dtype=np.int64) * STEP_MS, "mid": midf, "spread": a - b,
                "microprice": (b * aqf + a * bqf) / tot, "bid_px": b, "ask_px": a, "bid_qty": bqf, "ask_qty": aqf,
                "trade_buy_vol": buy, "trade_sell_vol": sell, "trade_vol": buy + sell,
                "n_quote_updates": (np.nan_to_num(np.asarray(extra["n_quote_updates"], dtype=np.float64), nan=0.0)
                                    if "n_quote_updates" in extra else np.where(np.isnan(bid), 0.0, 1.0)), "trade_n": cnt, "last_px": last}
        # book levels 2-5: real columns when present, otherwise the schema cannot be satisfied -> degraded
        lv = {k: f(extra[k]) for k in _LVL_COLS if k in extra}
        if len(lv) != len(_LVL_COLS):
            return None, None, "replay data has no 5-level book (levels 2-5 missing); re-import with import-bybit"
        cols.update(lv)
        cols.update({"bid_px1": b, "ask_px1": a, "bid_qty1": bqf, "ask_qty1": aqf})
        # depth bands (cumulative size within X bp of mid): use the file's full-book columns, else the top-5 levels
        for side in ("bid", "ask"):
            for bn, bp_ in _BANDS.items():
                c = f"{side}_dep_{bn}"
                if c in extra:
                    cols[c] = np.nan_to_num(f(extra[c]))
                else:
                    tot_q = np.zeros(n)
                    for k in range(1, 6):
                        px = (b if side == "bid" else a) if k == 1 else cols[f"{side}_px{k}"]
                        q = (bqf if side == "bid" else aqf) if k == 1 else cols[f"{side}_qty{k}"]
                        tot_q += np.where(np.abs(px - midf) / midf * 1e4 <= bp_, q, 0.0)
                    cols[c] = tot_q
        # order-flow imbalance per step: file columns when present, else Cont OFI from the gridded levels
        def _ofi(names, ks):
            for nm in names:
                if nm in extra:
                    return np.nan_to_num(extra[nm])
            acc = np.zeros(n)
            for k in ks:
                g = (lambda s_, kind: cols[f"{s_}_{kind}{k}"]) if k > 1 else (lambda s_, kind: cols[f"{s_}_{kind}1"])
                acc += _ofi_level(g("bid", "px"), g("bid", "qty"), g("ask", "px"), g("ask", "qty"))
            return acc
        cols["ofi_l1"] = _ofi(["ofi_l1", "ofi_1"], [1])
        cols["ofi_l5"] = _ofi(["ofi_l5", "ofi_5"], [1, 2, 3, 4, 5])
        df = pd.DataFrame(cols)
        X, _ = compute_features(df, 0)
        if X.ndim != 2 or X.shape[1] != len(AI_NAMES):
            return None, None, f"feature width {X.shape} != len(FEATURE_NAMES)={len(AI_NAMES)}"
        return X.astype(np.float32), list(AI_NAMES), None
    except Exception as e:  # noqa: BLE001
        log.warning("ai_models feature build failed (%s): model window DEGRADED, rule quoter will be used", e)
        return None, None, f"feature build failed ({e})"


_HEAD = {
    "positive": ["{n} sees steady inflows as traders turn constructive", "Analysts lift near-term outlook for {n}",
                 "{n} volumes pick up alongside a broad risk-on tone"],
    "negative": ["{n} slips as traders trim risk", "Cautious tone weighs on {n} after a sharp move",
                 "Large sell orders pressure {n} in thin liquidity"],
    "neutral": ["{n} trades in a narrow range ahead of data", "Desk note: {n} liquidity steady, spreads unchanged",
                "{n} consolidates as volatility cools"],
}


class ReplayStore:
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
        return "real Bybit data" if self.venue == "bybit" else "real market data"

    @property
    def preroll(self) -> int:
        return PREROLL_STEPS

    # ---- time --------------------------------------------------------
    def hist_ts(self, sess: Session, i: int) -> int:
        return sess.t0 + i * STEP_MS

    def display_ts(self, sess_no: int, i: int) -> int:
        return DISPLAY_OPEN_MS + (i - PREROLL_STEPS) * STEP_MS + sess_no * DAY_MS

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
            step = (int(sd.tt[j]) - sess.t0) // STEP_MS
            disp = self.display_ts(sess_no, 0) + (step * STEP_MS) + (int(sd.tt[j]) - sess.t0) % STEP_MS
            out.append({"t_ms": disp, "price": float(sd.tp[j]), "qty": float(sd.tq[j]),
                        "side": "buy" if sd.tside[j] > 0 else "sell"})
        return out

    def candles(self, sess: Session, sym: str, i: int, sess_no: int, tf_s: int, limit: int):
        if sym not in sess.data:
            return []
        sd = sess.data[sym]
        hi = i + 1
        mid = sd.mid[:hi]
        disp = self.display_ts(sess_no, 0) + np.arange(hi) * STEP_MS
        valid = ~np.isnan(mid)
        mid, disp = mid[valid], disp[valid]
        if not len(mid):
            return []
        key = disp // (tf_s * 1000)
        starts = np.concatenate([[0], np.flatnonzero(np.diff(key)) + 1])
        ends = np.concatenate([starts[1:], [len(mid)]])
        # volume from trades
        tkey = (self.display_ts(sess_no, 0) + ((sd.tt - sess.t0) // STEP_MS) * STEP_MS) // (tf_s * 1000)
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

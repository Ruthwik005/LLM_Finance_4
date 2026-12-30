"""News scoring (FinBERT, offline, score-once cache) and leak-free per-step news features.

* score_texts(): backend 'finbert' (ProsusAI/finbert, CC BY-NC-SA 4.0; labels 0=positive,1=negative,2=neutral) or 'lexicon'
  (a tiny keyword stub so smoke runs work without transformers; it is NOT FinBERT and is labelled as such in every output).
* news_step_features(): at each step t only items with published_at + delay <= t are visible (default delay 60 s).
  5-d vector: decayed_score (30 min half-life), count_30m, minutes_since_last (cap 240), has_news, max_abs_score_30m.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ai_models.common import STEP_MS

POS_WORDS = {"surges", "beats", "record", "upgrade", "gains", "growth", "rises", "rally", "approves", "bullish"}
NEG_WORDS = {"plunges", "misses", "downgrade", "losses", "lawsuit", "weak", "falls", "selloff", "probe", "bearish"}


def lexicon_scores(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), 3), np.float32)        # (pos, neg, neu) like FinBERT order
    for i, t in enumerate(texts):
        w = {x.strip("(),.:").lower() for x in t.split()}
        p, n = len(w & POS_WORDS), len(w & NEG_WORDS)
        tot = p + n + 1.0
        out[i] = (p / tot * 0.9, n / tot * 0.9, 1 - 0.9 * (p + n) / tot)
    return out


def finbert_scores(texts: list[str], batch_size: int = 32, max_tokens: int = 64, device: str | None = None) -> np.ndarray:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    mdl = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").eval()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    mdl.to(dev)
    order = np.argsort([len(t) for t in texts])           # length-sorted batches = much faster
    out = np.zeros((len(texts), 3), np.float32)
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            ids = order[i:i + batch_size]
            enc = tok([texts[k] for k in ids], padding=True, truncation=True, max_length=max_tokens, return_tensors="pt").to(dev)
            out[ids] = torch.softmax(mdl(**enc).logits, -1).cpu().numpy()
    return out                                              # columns: positive, negative, neutral (ProsusAI label order)


def score_texts(texts: list[str], backend: str, **kw) -> np.ndarray:
    return lexicon_scores(texts) if backend == "lexicon" else finbert_scores(texts, **kw)


def news_step_features(ts_ms: np.ndarray, avail_ms: np.ndarray, score: np.ndarray, half_life_min: float = 30.0) -> np.ndarray:
    """ts_ms: step times (ascending); avail_ms: publication + delay, score in [-1, 1]. Fully vectorised over steps."""
    n = len(ts_ms)
    out = np.zeros((n, 5), np.float32)
    out[:, 2] = 240.0
    if len(avail_ms) == 0:
        return out
    o = np.argsort(avail_ms, kind="stable")
    a, s = avail_ms[o].astype(np.int64), score[o].astype(np.float64)
    lam = np.log(2) / (half_life_min * 60_000.0)
    # decayed sum right after each event (recursive over events only: far fewer than steps)
    D = np.empty(len(a))
    acc, last = 0.0, a[0]
    for i in range(len(a)):
        acc = acc * np.exp(-lam * (a[i] - last)) + s[i]
        D[i], last = acc, a[i]
    hi = np.searchsorted(a, ts_ms, side="right")           # number of events visible at t (avail <= t)
    lo = np.searchsorted(a, ts_ms - 30 * 60_000, side="right")
    has = hi > 0
    k = np.maximum(hi - 1, 0)
    dt = (ts_ms - a[k]).astype(np.float64)
    out[:, 0] = np.where(has, D[k] * np.exp(-lam * dt), 0.0)
    out[:, 1] = hi - lo
    out[:, 2] = np.where(has, np.minimum(dt / 60_000.0, 240.0), 240.0)
    out[:, 3] = (hi - lo > 0).astype(np.float32)
    # windowed max |score| via sparse table
    absr = np.abs(s)
    levels = [absr]
    j = 1
    while (1 << j) <= len(absr):
        prev = levels[-1]
        levels.append(np.maximum(prev[:-(1 << (j - 1))], prev[(1 << (j - 1)):]))
        j += 1
    cnt = hi - lo
    mx = np.zeros(n)
    m = cnt > 0
    if m.any():
        lg = np.floor(np.log2(cnt[m])).astype(int)
        l_, h_ = lo[m], hi[m]
        vals = np.empty(m.sum())
        for lev in np.unique(lg):
            sel = lg == lev
            tab = levels[lev]
            vals[sel] = np.maximum(tab[l_[sel]], tab[h_[sel] - (1 << lev)])
        mx[m] = vals
    out[:, 4] = mx
    return out

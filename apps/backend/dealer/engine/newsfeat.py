"""Per-step 5-d news vector, IDENTICAL to ai_models.quoteo_train.news_step_features (training side).

Keys passed in the model state dict (RAW units, the serving quoter standardises with the model's news_scaler):
  news_score            decayed sum of visible headline scores (30-min half-life), unbounded
  news_count_30m        headlines visible in the last 30 min
  news_mins_since_last  minutes since the latest visible headline (cap 240; 240 when none)
  has_news              1 if news_count_30m > 0 else 0
  news_max_abs          max |score| among headlines in the last 30 min
A headline published at t is visible from t + 60 s. News off / disabled in the card -> zeros, has_news=0, mins_since_last=0
(the serving quoter then feeds zeros, as in training with news disabled).
"""
from __future__ import annotations

import math

DELAY_MS = 60_000
WIN_MS = 30 * 60_000
CAP_MIN = 240.0
ZERO = {"news_score": 0.0, "news_count_30m": 0.0, "news_mins_since_last": 0.0, "has_news": 0, "news_max_abs": 0.0}


def step_features(now_ms: float, events: list[tuple[float, float]], halflife_min: float = 30.0,
                  delay_ms: int = DELAY_MS) -> dict:
    """events: [(publish_ms, score)] (any order). now_ms on the same clock."""
    lam = math.log(2) / (halflife_min * 60_000.0)
    ev = sorted((p + delay_ms, s) for p, s in events)
    acc, last, n_vis, last_avail = 0.0, None, 0, None
    cnt, mx = 0, 0.0
    for a, s in ev:
        if a > now_ms:
            break
        acc = acc * (math.exp(-lam * (a - last)) if last is not None else 1.0) + s
        last, last_avail, n_vis = a, a, n_vis + 1
        if a > now_ms - WIN_MS:
            cnt += 1
            mx = max(mx, abs(s))
    if n_vis == 0:
        return {"news_score": 0.0, "news_count_30m": 0.0, "news_mins_since_last": CAP_MIN, "has_news": 0, "news_max_abs": 0.0}
    dt = now_ms - last_avail
    return {"news_score": acc * math.exp(-lam * dt), "news_count_30m": float(cnt),
            "news_mins_since_last": min(dt / 60_000.0, CAP_MIN), "has_news": 1 if cnt > 0 else 0, "news_max_abs": mx}


def load_btc_news(path):
    """Offline FinBERT scores with real publication and availability times."""
    import pandas as pd
    if not path:
        return []
    frame = pd.read_parquet(path).sort_values("available_ms")
    result = []
    for row in frame.itertuples(index=False):
        published = pd.Timestamp(row.published_at_utc)
        if (row.symbol != "BTCUSDT" or published.tz is None or not -1 <= row.score <= 1
                or row.available_ms < int(published.timestamp()*1000) + DELAY_MS):
            raise ValueError("invalid matched BTC news")
        result.append((int(row.available_ms), float(row.score)))
    return result

"""Score news headlines ONCE (cached by news_id) and build the per-step 5-d news features for each split.

    python -m ai_models.data.download_news synthetic --start 2023-06-01 --end 2023-06-12          # smoke placeholder headlines
    python -m ai_models.train.score_news --config fast_smoke.yaml --news ai_models/storage/news/synthetic_news.parquet
    python -m ai_models.train.score_news --news storage/news/benzinga.parquet --backend finbert --limit 150000   # real FinBERT, subsample
Outputs: storage/news/news_scores.parquet (cache: news_id, pos, neg, neu, score, backend) and <run>/news/news_{split}.npy (N,5 scaled).
News is UNMATCHED to crypto on PATH A: it is a functional demo / placebo control (plan 3.7). `news.matched` stays false.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from ai_models.common import STORAGE, add_common_args, config_from_args, read_json, run_dir, set_threads, write_json
from ai_models.models.finbert import news_step_features, score_texts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--news", default=str(STORAGE / "news/synthetic_news.parquet"))
    ap.add_argument("--backend", default=None, help="finbert | lexicon (default from config news.backend)")
    ap.add_argument("--limit", type=int, default=0, help="score at most N headlines (random subsample)")
    ap.add_argument("--time-shift-days", type=float, default=0.0, help="shift all publication times (placebo / remap for demos)")
    a = ap.parse_args()
    cfg = config_from_args(a)
    set_threads(cfg)
    nc = cfg["news"]
    backend = a.backend or nc["backend"]
    news = pd.read_parquet(a.news)
    if a.limit and len(news) > a.limit:
        news = news.sample(a.limit, random_state=cfg["seed"]).sort_values("published_at_utc")
    cache_p = STORAGE / "news/news_scores.parquet"
    cache = pd.read_parquet(cache_p) if cache_p.exists() else pd.DataFrame(columns=["news_id", "pos", "neg", "neu", "score", "backend"])
    cache = cache[cache.backend == backend]
    todo = news[~news.news_id.isin(cache.news_id)]
    t0 = time.time()
    if len(todo):
        sc = score_texts(todo.headline.tolist(), backend, batch_size=nc["batch_size"], max_tokens=nc["max_tokens"]) if backend == "finbert" \
            else score_texts(todo.headline.tolist(), backend)
        new = pd.DataFrame({"news_id": todo.news_id.to_numpy(), "pos": sc[:, 0], "neg": sc[:, 1], "neu": sc[:, 2],
                            "score": sc[:, 0] - sc[:, 1], "backend": backend})
        old_all = pd.read_parquet(cache_p) if cache_p.exists() else new.iloc[:0]
        pd.concat([old_all, new]).drop_duplicates(["news_id", "backend"]).to_parquet(cache_p, index=False)
        cache = pd.concat([cache, new])
    print(f"scored {len(todo)} new / {len(news)} headlines with backend={backend} in {time.time() - t0:.1f}s (rest from cache)")
    j = news.merge(cache[["news_id", "score"]], on="news_id")
    avail = pd.to_datetime(j.published_at_utc, utc=True).dt.as_unit("ms").astype("int64").to_numpy() + int(nc["delay_s"] * 1000) \
        + int(a.time_shift_days * 86_400_000)
    fdir, ndir = run_dir(cfg, "features", create=False), run_dir(cfg, "news")
    train_stats = None
    for name in ("train", "val", "test"):
        ts = np.load(fdir / name / "meta.npz")["ts_ms"]
        feats = news_step_features(ts, avail, j.score.to_numpy(), nc["decay_halflife_min"])
        if name == "train":                              # standardise on TRAIN only
            mu, sd = feats.mean(0), feats.std(0)
            sd[sd < 1e-6] = 1.0
            train_stats = {"mean": mu.tolist(), "std": sd.tolist()}
        np.save(ndir / f"news_{name}.npy", ((feats - np.asarray(train_stats["mean"])) / np.asarray(train_stats["std"])).astype(np.float32))
        print(f"  {name}: share of steps with news in last 30 min = {float((feats[:, 3] > 0).mean()):.3f}")
    write_json(ndir / "news_meta.json", {"backend": backend, "scaler": train_stats, "delay_s": nc["delay_s"], "n_headlines": int(len(j)),
                                         "matched": bool(nc["matched"]), "source": a.news,
                                         "note": "lexicon backend is a smoke stub, not FinBERT" if backend == "lexicon" else "ProsusAI/finbert (CC BY-NC-SA 4.0)"})


if __name__ == "__main__":
    main()

"""Environment data: memory-mapped features/signals/embeddings/news for one split + valid episode starts."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ai_models.common import STEP_MS, read_json, run_dir


class EnvData:
    def __init__(self, cfg: dict, split: str, enc_name: str = "encoder", rl_start_row: int = 0, episode_steps: int | None = None,
                 news_placebo: bool = False):
        fdir = run_dir(cfg, "features", create=False) / split
        edir = run_dir(cfg, enc_name, create=False)
        self.split = split
        a = fdir / "arrays"
        ld = lambda k: np.asarray(np.load(a / f"{k}.npy"))  # noqa: E731
        self.mid, self.bid_px, self.ask_px = ld("mid"), ld("bid_px"), ld("ask_px")
        self.tmin, self.tmax = ld("trade_min_px"), ld("trade_max_px")
        self.buy_vol, self.sell_vol = ld("trade_buy_vol"), ld("trade_sell_vol")
        self._arrays_dir = a
        self.lvl = None                                         # optional 5-level book arrays, only for the queue_aware fill heuristic
        if cfg["env"].get("fill_mode") == "queue_aware":
            self.load_levels()
        m = np.load(fdir / "meta.npz")
        self.ts, self.seg, self.gap, self.valid = m["ts_ms"], m["seg"], m["gap"], m["valid"]
        self.n = len(self.mid)
        self.emb = np.load(edir / f"embeddings_{split}.npy", mmap_mode="r")
        sdir = run_dir(cfg, "signals", create=False)
        self.sig = np.load(sdir / f"signals_{split}.npy", mmap_mode="r") if (sdir / f"signals_{split}.npy").exists() else None
        ndir = run_dir(cfg, "news", create=False)
        nf = ndir / f"news_{'placebo_' if news_placebo else ''}{split}.npy"      # placebo = same arrival times, scores shuffled
        self.news = np.load(nf, mmap_mode="r") if nf.exists() else None
        self.news_placebo = news_placebo
        self.embed_dim = self.emb.shape[1]
        T = int(episode_steps or cfg["env"]["episode_steps"])
        warm = int(cfg["env"]["warmup_steps"])
        i = np.arange(self.n)
        seg_first = np.r_[0, np.flatnonzero(np.diff(self.seg)) + 1]
        counts = np.diff(np.r_[seg_first, self.n])
        pos = i - np.repeat(seg_first, counts)
        gcum = np.cumsum(self.gap.astype(np.int64))
        j = np.minimum(i + T + 2, self.n - 1)
        ok = self.valid & (pos >= warm) & (i >= rl_start_row) & (i + T + 2 < self.n) & (self.seg[j] == self.seg) & (gcum[j] - gcum == 0)
        emb_ok = np.empty(self.n, bool)                      # rows whose encoder window was invalid have an all-zero embedding
        for c0 in range(0, self.n, 1_000_000):
            emb_ok[c0:c0 + 1_000_000] = np.asarray(np.abs(self.emb[c0:c0 + 1_000_000, :4]).sum(1) > 0)
        ok &= emb_ok
        self.starts = np.flatnonzero(ok)
        if len(self.starts) == 0:
            raise ValueError(f"no valid episode starts in split {split} (episode_steps={T}, warmup={warm})")
        fut = np.minimum(i + 120, self.n - 1)
        self.fut_ret_120 = np.where(self.seg[fut] == self.seg, self.mid[fut] / self.mid - 1.0, 0.0)  # dealer-flow simulator ONLY
        self.day_idx = m["day_idx"]

    def load_levels(self) -> None:
        a = self._arrays_dir
        need = [f"{s}_{k}{i}" for i in range(2, 6) for s in ("bid", "ask") for k in ("px", "qty")] + ["bid_dep_5bp", "ask_dep_5bp"]
        if not all((a / f"{k}.npy").exists() for k in need):
            raise ValueError("fill_mode=queue_aware needs level/depth arrays; rebuild features from a Bybit replay with 5 levels")
        ld = lambda k: np.asarray(np.load(a / f"{k}.npy"))  # noqa: E731
        self.lvl = {k: ld(k) for k in need}
        self.lvl.update({"bid_px1": self.bid_px, "ask_px1": self.ask_px, "bid_qty1": ld("bid_qty"), "ask_qty1": ld("ask_qty")})

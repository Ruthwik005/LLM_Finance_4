"""Vectorised market-making environment (numpy, n_envs episodes stepped together; no Python loop over envs).

Per step (500 ms): decode action -> quotes (bp of mid, 2+2 levels, risk layer) -> latency queue -> fills in the NEXT bucket
-> accounting -> reward = 1e4 * (cash_flow + dMTM_inventory - fees)/N_ref - inventory penalty - quote-churn penalty.
Fill modes: queue_aware (optional HEURISTIC using 5-level depth, see _queue_ahead), snapshot_approx (a trade at <= our bid price fills us up to that bucket's volume), conservative (strictly through the
price, half the volume), dealer_flow (synthetic Poisson user flow; informed users use the future BY CONSTRUCTION: circular, plan 5.6).
"""
from __future__ import annotations

import numpy as np

from ai_models.common import OBS_PRIVATE
from ai_models.env.data import EnvData
from ai_models.env.quote_builder import decode

NEWS_DIM, SIG_DIM = 5, 12


class VecMMEnv:
    def __init__(self, data: EnvData, env_cfg: dict, tick: float, n_envs: int, seed: int = 0, use_signals: bool = True,
                 use_news: bool = False, episode_steps: int | None = None, fill_mode: str | None = None, auto_reset: bool = True):
        self.d, self.c, self.tick, self.n = data, dict(env_cfg), tick, n_envs
        if fill_mode:
            self.c["fill_mode"] = fill_mode
        if self.c.get("fill_mode") == "queue_aware" and data.lvl is None:
            data.load_levels()
        self.rng = np.random.default_rng(seed)
        self.T = int(episode_steps or self.c["episode_steps"])
        self.lat = int(self.c["latency_steps"])
        self.reward_mode = str(self.c.get("reward_mode", "mtm"))             # mtm (plan default) | markout
        self.markout_steps = int(self.c.get("markout_steps", 20))
        self.use_signals, self.use_news, self.auto_reset = use_signals, use_news, auto_reset
        self.E = data.embed_dim
        self.obs_dim = self.E + SIG_DIM + NEWS_DIM + OBS_PRIVATE
        self.zmax = float(self.c["max_inventory"])
        self.starts_fixed = None
        self.idx = np.zeros(n_envs, np.int64)

    # ---------------------------------------------------------------- reset
    def reset(self, starts: np.ndarray | None = None) -> np.ndarray:
        n = self.n
        if starts is None:
            starts = self.rng.choice(self.d.starts, size=n)
        starts = np.asarray(starts, dtype=np.int64)
        if len(starts) != n:
            raise ValueError("starts must have n_envs entries")
        self._reset_rows(np.arange(n), starts)
        return self.current_obs()

    def _reset_rows(self, rows: np.ndarray, starts: np.ndarray) -> None:
        if not hasattr(self, "z"):
            n = self.n
            self.z, self.cash, self.t = np.zeros(n), np.zeros(n), np.zeros(n, np.int64)
            self.pend = np.zeros((n, max(self.lat, 1), 8))
            self.prev_b1, self.prev_a1 = np.zeros(n), np.zeros(n)
            self.priv = np.zeros((n, 4))
            self.prev_act = np.zeros((n, 2))
            self.ep_ret, self.ep_pnl_bp = np.zeros(n), np.zeros(n)
        self.idx[rows] = starts
        self.z[rows], self.cash[rows], self.t[rows] = 0.0, 0.0, 0
        self.pend[rows] = 0.0
        self.prev_b1[rows] = self.prev_a1[rows] = np.nan
        self.priv[rows] = 0.0
        self.prev_act[rows] = 0.0
        self.ep_ret[rows] = 0.0
        self.start_idx = getattr(self, "start_idx", np.zeros(self.n, np.int64))
        self.start_idx[rows] = starts

    # ---------------------------------------------------------------- observation
    def current_obs(self) -> np.ndarray:
        d, i = self.d, self.idx
        o = np.zeros((self.n, self.obs_dim), np.float32)
        o[:, :self.E] = d.emb[i]
        k = self.E
        if self.use_signals and d.sig is not None:
            o[:, k:k + SIG_DIM] = d.sig[i]
        k += SIG_DIM
        if self.use_news and d.news is not None:
            o[:, k:k + NEWS_DIM] = d.news[i]
        k += NEWS_DIM
        zmax = self.zmax
        o[:, k] = np.clip(self.z / zmax, -1, 1)
        o[:, k + 1] = 1.0                                   # cash: trained with ample cash (constant; serving ignores cash_norm)
        o[:, k + 2:k + 6] = self.priv                        # fractions of the per-side volume currently quoted (b1, b2, a1, a2)
        o[:, k + 6:k + 8] = self.prev_act                    # previous centre / spread actions in [-1, 1]: the churn penalty depends on the last quote
        return o

    def raw(self) -> dict:
        """Raw (unscaled) state for rule experts."""
        d, i = self.d, self.idx
        sig = np.asarray(d.sig[i]) if d.sig is not None else np.full((self.n, 12), 1 / 3)
        return {"mid": d.mid[i], "bid": d.bid_px[i], "ask": d.ask_px[i], "z_norm": np.clip(self.z / self.zmax, -1, 1),
                "p_down_1m": sig[:, 3], "p_up_1m": sig[:, 5]}

    # ---------------------------------------------------------------- step
    def _queue_ahead(self, rows, px, side: str, cancel_frac: float) -> np.ndarray:
        """Displayed size at prices at least as good as `px` (levels 1-5 of the book at the decision row), scaled by (1 - cancel_frac)."""
        L = self.d.lvl
        tot = np.zeros(self.n)
        for k in range(1, 6):
            p, q = L[f"{side}_px{k}"][rows], L[f"{side}_qty{k}"][rows]
            with np.errstate(invalid="ignore"):
                better = (p >= px) if side == "bid" else (p <= px)
            tot += np.where(better, q, 0.0)
        with np.errstate(invalid="ignore"):
            beyond = (px < L["bid_px5"][rows]) if side == "bid" else (px > L["ask_px5"][rows])
        tot = np.where(beyond, np.maximum(tot, L[f"{side}_dep_5bp"][rows]), tot)
        return np.nan_to_num(tot, nan=0.0) * (1.0 - cancel_frac)

    def step(self, actions: np.ndarray):
        c, d, i = self.c, self.d, self.idx
        mid0 = d.mid[i]
        q = decode(actions, mid0, self.z, c, self.tick)
        new = np.stack([q["bid1"], q["bid2"], q["ask1"], q["ask2"], q["sb1"], q["sb2"], q["sa1"], q["sa2"]], axis=1)
        if self.lat > 0:
            live = self.pend[:, 0].copy()
            self.pend = np.concatenate([self.pend[:, 1:], new[:, None]], axis=1)
        else:
            live = new
        j = i + 1
        b1, b2, a1, a2, sb1, sb2, sa1, sa2 = (live[:, k] for k in range(8))
        mode = c["fill_mode"]
        fb1 = fb2 = fa1 = fa2 = np.zeros(self.n)
        if mode == "dealer_flow":
            cap_sell, cap_buy = self._dealer_demand(j, mid0, b1, a1)
            th_b1 = th_b2 = th_a1 = th_a2 = np.ones(self.n, bool)
        elif mode == "queue_aware":
            # HEURISTIC (not a queue simulation: no order ids / queue positions exist in the data). Displayed size at prices at least as
            # good as our quote (levels 1-5 at decision time, else the 5 bp depth band), times (1 - queue_cancel_frac), must trade through
            # before we fill. Sensitivity over queue_cancel_frac is required when reporting results.
            cf = float(c.get("queue_cancel_frac", 0.3))
            th_b1 = th_b2 = th_a1 = th_a2 = np.ones(self.n, bool)
            qb1, qb2 = self._queue_ahead(i, b1, "bid", cf), self._queue_ahead(i, b2, "bid", cf)
            qa1, qa2 = self._queue_ahead(i, a1, "ask", cf), self._queue_ahead(i, a2, "ask", cf)
            tmin, tmax = d.tmin[j], d.tmax[j]
            with np.errstate(invalid="ignore"):
                th_b1, th_b2, th_a1, th_a2 = tmin <= b1, tmin <= b2, tmax >= a1, tmax >= a2
            cap_sell, cap_buy = d.sell_vol[j], d.buy_vol[j]
            # per-quote capacity after the queue ahead is consumed; level 1 fills first, level 2 queues behind it
            cap_b1, cap_b2 = np.maximum(cap_sell - qb1, 0.0), np.maximum(cap_sell - qb2, 0.0)
            cap_a1, cap_a2 = np.maximum(cap_buy - qa1, 0.0), np.maximum(cap_buy - qa2, 0.0)
        else:
            cons = mode == "conservative"
            share = c["conservative_fill_share"] if cons else 1.0
            cap_sell, cap_buy = d.sell_vol[j] * share, d.buy_vol[j] * share
            tmin, tmax = d.tmin[j], d.tmax[j]
            with np.errstate(invalid="ignore"):
                if cons:
                    th_b1, th_b2, th_a1, th_a2 = tmin < b1, tmin < b2, tmax > a1, tmax > a2
                else:
                    th_b1, th_b2, th_a1, th_a2 = tmin <= b1, tmin <= b2, tmax >= a1, tmax >= a2
        room_buy, room_sell = np.maximum(self.zmax - self.z, 0.0), np.maximum(self.zmax + self.z, 0.0)
        if mode == "queue_aware":
            fb1 = np.minimum(np.minimum(sb1, cap_b1), room_buy) * th_b1
            fb2 = np.minimum(np.minimum(sb2, cap_b2 - fb1), room_buy - fb1) * th_b2
            fa1 = np.minimum(np.minimum(sa1, cap_a1), room_sell) * th_a1
            fa2 = np.minimum(np.minimum(sa2, cap_a2 - fa1), room_sell - fa1) * th_a2
        else:
            fb1 = np.minimum(np.minimum(sb1, cap_sell), room_buy) * th_b1
            fb2 = np.minimum(np.minimum(sb2, cap_sell - fb1), room_buy - fb1) * th_b2
            fa1 = np.minimum(np.minimum(sa1, cap_buy), room_sell) * th_a1
            fa2 = np.minimum(np.minimum(sa2, cap_buy - fa1), room_sell - fa1) * th_a2
        fb2, fa2 = np.maximum(fb2, 0.0), np.maximum(fa2, 0.0)
        buy_q, sell_q = fb1 + fb2, fa1 + fa2                 # dealer buys at bids, sells at asks
        cash_flow = -(b1 * fb1 + b2 * fb2) + (a1 * fa1 + a2 * fa2)
        fee = c["fee_bp"] / 1e4 * (b1 * fb1 + b2 * fb2 + a1 * fa1 + a2 * fa2)
        z_old = self.z
        self.z = z_old + buy_q - sell_q
        self.cash = self.cash + cash_flow - fee
        mid1 = d.mid[j]
        dmtm = cash_flow + self.z * mid1 - z_old * mid0
        zthr = c["inv_threshold_frac"] * self.zmax
        inv_pen = c["inv_penalty_bp"] * np.abs(self.z) / self.zmax * (np.abs(self.z) > zthr)
        with np.errstate(invalid="ignore"):
            churn_bp = np.nan_to_num((np.abs(q["bid1"] - self.prev_b1) + np.abs(q["ask1"] - self.prev_a1)) / mid0 * 1e4, nan=0.0)
        if self.reward_mode == "markout":
            # variance-reduced, action-attributable reward: every fill is revalued at the mid `markout_steps` later (the agent never sees the future,
            # only the reward does) instead of carrying the whole inventory's mark-to-market noise. The ledger/equity metrics stay true mark-to-market.
            midk = d.mid[np.minimum(j + self.markout_steps, self.d.n - 1)]
            core = (midk * buy_q - (b1 * fb1 + b2 * fb2)) + ((a1 * fa1 + a2 * fa2) - midk * sell_q)
        else:
            core = dmtm
        reward = 1e4 * (core - fee) / c["n_ref"] - inv_pen - c["churn_penalty"] * churn_bp
        self.prev_b1, self.prev_a1 = q["bid1"], q["ask1"]
        vol = c["volume_per_side_frac"] * self.zmax
        self.priv = np.stack([q["sb1"], q["sb2"], q["sa1"], q["sa2"]], axis=1) / vol
        self.prev_act = np.clip(np.asarray(actions, dtype=np.float64)[:, :2], -1.0, 1.0)
        self.idx = j
        self.t = self.t + 1
        self.ep_ret += reward
        done = self.t >= self.T
        info = {"fill_buy_qty": buy_q, "fill_sell_qty": sell_q,
                "fill_buy_px": np.where(buy_q > 0, (b1 * fb1 + b2 * fb2) / np.maximum(buy_q, 1e-12), np.nan),
                "fill_sell_px": np.where(sell_q > 0, (a1 * fa1 + a2 * fa2) / np.maximum(sell_q, 1e-12), np.nan),
                "z": self.z.copy(), "mid": mid1, "equity": self.cash + self.z * mid1, "row": j,
                "quote_bid1": q["bid1"], "quote_ask1": q["ask1"], "market_spread_bp": (d.ask_px[j] - d.bid_px[j]) / mid1 * 1e4,
                "fee": fee, "spread_capture": (a1 * fa1 + a2 * fa2 - mid1 * sell_q) + (mid1 * buy_q - (b1 * fb1 + b2 * fb2)),
                "ep_return": np.where(done, self.ep_ret, np.nan)}
        next_obs = self.current_obs()
        if done.any() and self.auto_reset:
            rows = np.flatnonzero(done)
            self._reset_rows(rows, self.rng.choice(self.d.starts, size=len(rows)))
        return next_obs, reward.astype(np.float32), done, info

    # ---------------------------------------------------------------- dealer-flow simulator
    def _dealer_demand(self, j, mid0, b1, a1):
        c = self.c["dealer_flow"]
        n = self.n
        total = self.rng.poisson(c["arrival_per_step"], n)
        informed = self.rng.random(n) < c["informed_frac"]
        up = self.d.fut_ret_120[j] > 0
        p_buy = np.where(informed, np.where(up, c["informed_accuracy"], 1 - c["informed_accuracy"]), 0.5)
        n_buy = self.rng.binomial(total, p_buy)
        n_sell = total - n_buy
        sens = c["price_sensitivity_bp"]
        # users only trade if the quote is not far from mid (thinning): a buyer looks at the ask, a seller at the bid
        keep_buy = np.exp(-np.maximum((a1 - mid0) / mid0 * 1e4, 0) / sens)
        keep_sell = np.exp(-np.maximum((mid0 - b1) / mid0 * 1e4, 0) / sens)
        n_buy = self.rng.binomial(n_buy, np.clip(keep_buy, 0, 1)); n_sell = self.rng.binomial(n_sell, np.clip(keep_sell, 0, 1))
        mu, sg = c["size_lognormal_mu"], c["size_lognormal_sigma"]

        def size(k):
            s = np.where(k > 0, np.sqrt(sg**2 / np.maximum(k, 1)), 0.0)
            return k * np.exp(mu + 0.5 * sg**2) * np.exp(s * self.rng.standard_normal(n) - 0.5 * s**2)
        return size(n_sell), size(n_buy)       # (user sells -> hit our bids, user buys -> lift our asks)

"""The trading engine: single writer of trading state.

All state-changing commands (orders, replay steps, admin actions, funding) run on one asyncio task, one DB
transaction per command (state + ledger + event + explanation). Core methods are plain sync functions so they can
also be driven directly by scripts.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from decimal import ROUND_DOWN, ROUND_UP, Decimal

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from ..config import settings
from ..db import SessionLocal, init_db, now_ms
from ..errors import ApiError
from ..instruments import INSTRUMENTS, SYMBOLS, Instrument
from ..market.store import MarketDataProvider
from ..models import (Account, Alert, AuditLog, CapitalEvent, EngineEvent, EngineState, Fill, HouseInventory,
                      HouseState, Holding, IdempotencyKey, Order, OrderEvent, PnlSnapshot, Quote, RestockEvent,
                      TradeMarkout, User, Watchlist)
from ..money import BP, ONE, ZERO, ceil_step, d, floor_step, fs, q8, quant
from ..quoter.model import ModelHolder
from ..quoter.rule import RuleQuoter
from . import ledger, telemetry

log = logging.getLogger("dealer.engine")

STEP_S = 0.5
QUOTE_MAX_AGE_MS = 1500
RING = 600
MARKOUT_H = (10, 60, 300)
ACTIVE = ("open", "partly_filled")


@dataclass
class Level:
    price: Decimal
    size: Decimal
    remaining: Decimal


@dataclass
class QuoteRec:
    version: int
    symbol: str
    mid: Decimal
    bids: list[Level]
    asks: list[Level]
    mode: str
    halted: bool
    halt_reason: str | None
    created_wall: int
    valid_until: int
    hist_ts: int
    market: dict
    raw: dict
    adjustments: list[str]
    signals: dict | None
    model_info: dict
    run_id: int
    session_no: int
    idx: int
    hash: str = ""
    superseded_wall: int | None = None
    qid: int | None = None
    posted_bids: list = field(default_factory=list)
    posted_asks: list = field(default_factory=list)

    def best_bid(self):
        return self.posted_bids[0][0] if self.posted_bids else None

    def best_ask(self):
        return self.posted_asks[0][0] if self.posted_asks else None


@dataclass
class SymState:
    live: QuoteRec | None = None
    ring: "OrderedDict[int, QuoteRec]" = field(default_factory=OrderedDict)
    version: int = 0
    last_restock_idx: int = -10**9
    last_row: tuple | None = None


def default_limits(store: MarketDataProvider) -> dict:
    sess = store.sessions[0]
    mx, mn, moq = {}, {}, {}
    for sym, inst in INSTRUMENTS.items():
        m = store.mid_at(sess, sym, store.preroll) or inst.start_mid
        mx[sym] = fs(floor_step(Decimal("400000") / d(m), inst.lot))
        mn[sym] = "0"
        moq[sym] = fs(inst.max_order_qty)
    return {
        "max_inventory": mx, "min_inventory": mn, "max_order_qty": moq,
        "max_order_notional": "50000", "max_user_position": "100000", "max_user_orders_per_min": settings.max_orders_per_min,
        "max_distance_bp": "15", "min_half_spread_bp": "1.0", "max_half_spread_bp": "10", "max_skew_bp": "5",
        "max_daily_loss": "20000", "stale_data_ms": 2000, "model_timeout_ms": 150,
        "user_fee_bp": "0", "restock_fee_bp": "3", "restock_margin_bp": "0.5", "target_pct": "0.3",
        "restock_enabled": True, "low_cash_alert_level": "100000", "min_cash": "50000", "max_tolerance_bp": "100",
        "restock_cooldown_s": 60,
    }


def _dumps(x):
    return json.dumps(x, default=str, sort_keys=True)


class Engine:
    def __init__(self, store: MarketDataProvider, holder: ModelHolder | None = None, hub=None):
        self.store = store
        self.await_open = store.streaming
        self.holder = holder or ModelHolder()
        self.hub = hub
        self.rule = RuleQuoter(settings.rule)
        self.foic = RuleQuoter("foic")
        self.sym: dict[str, SymState] = {s: SymState() for s in SYMBOLS}
        self.cmds: deque = deque()
        self.wake = asyncio.Event() if _has_loop() else None
        self._stop = False
        self.out: list[tuple] = []
        self.pending_markouts: list[dict] = []
        self.order_times: dict[int, deque] = defaultdict(deque)
        self.alert_last: dict[str, float] = {}
        self.fallback_count = 0
        self.last_fallback_reason: str | None = None
        self.meters = {"data_age_ms": 0, "inference_ms": 0.0, "step_ms": 0.0}
        from .newsfeat import load_btc_news
        self.btc_news = load_btc_news(os.getenv("BTC_NEWS_PATH"))
        self.feed_id = None
        self.ready = False
        self.task: asyncio.Task | None = None
        self.last_ledger_check = 0.0
        self.ledger_status: dict = {"ok": True, "problems": []}
        self.acc: dict = {}
        self.es: dict = {}
        self.limits: dict = {}
        self.decision_log: dict[str, dict] = {}
        self.last_decision_pub = 0.0
        self.last_tick_ids: dict[str, tuple] = {}

    # ------------------------------------------------------------------ helpers
    @property
    def sess(self):
        return self.store.sessions[self.es["session_order"][self.es["session_no"] % len(self.es["session_order"])]]

    def L(self, key: str, sym: str | None = None) -> Decimal:
        v = self.limits[key]
        if isinstance(v, dict):
            v = v[sym]
        return d(v)

    def inst(self, sym: str) -> Instrument:
        return INSTRUMENTS[sym]

    def display_ts(self) -> int:
        return self.hist_ts()

    def hist_ts(self) -> int:
        return self.store.hist_ts(self.sess, self.es["idx"])

    def feed_ok(self):
        health = self.store.health()
        return health["healthy"] and health.get("age_ms", 0) <= int(self.limits["stale_data_ms"])

    def market_status(self) -> str:
        if not self.feed_ok():
            return "halted"
        if self.es["kill_switch"] or self.es["risk_halt"]:
            return "halted"
        if self.es["status"] != "running":
            return "paused"
        return "open"

    def _acc(self, k: str) -> Decimal:
        return self.acc[k]

    def mark(self, sym: str) -> Decimal:
        return self.acc["last_mid"].get(sym, ZERO)

    # ------------------------------------------------------------------ persistence of engine state
    def _load_state(self, s: Session) -> None:
        r = s.get(EngineState, 1)
        self.es = {
            "run_id": r.run_id, "run_seed": r.run_seed, "session_order": list(r.session_order),
            "session_no": r.session_no, "idx": r.idx, "speed": r.speed, "status": r.status,
            "quoter_mode": r.quoter_mode, "active_model": r.active_model, "kill_switch": r.kill_switch,
            "risk_halt": r.risk_halt, "news_on": r.news_on, "seq": r.engine_seq,
        }
        a = r.acc_json or {}
        self.acc = {k: d(a.get(k, "0")) for k in ("spread", "inv_effect", "fees", "restock_cost", "opening_cost",
                                                   "seam", "deposits")}
        self.acc["last_mid"] = {k: d(v) for k, v in (a.get("last_mid") or {}).items()}
        self.session_open = dict(r.session_open_json or {})
        self.limits = dict(r.limits_json)
        for sym, v in (r.versions_json or {}).items():
            self.sym[sym].version = int(v)

    def _save_state(self, s: Session) -> None:
        r = s.get(EngineState, 1)
        r.run_id, r.run_seed = self.es["run_id"], self.es["run_seed"]
        r.session_order, r.session_no, r.idx = self.es["session_order"], self.es["session_no"], self.es["idx"]
        r.speed, r.status = self.es["speed"], self.es["status"]
        r.quoter_mode, r.active_model = self.es["quoter_mode"], self.es["active_model"]
        r.kill_switch, r.risk_halt, r.news_on = self.es["kill_switch"], self.es["risk_halt"], self.es["news_on"]
        r.engine_seq = self.es["seq"]
        r.acc_json = {**{k: str(self.acc[k]) for k in ("spread", "inv_effect", "fees", "restock_cost", "opening_cost",
                                                        "seam", "deposits")},
                      "last_mid": {k: str(v) for k, v in self.acc["last_mid"].items()}}
        r.session_open_json = dict(self.session_open, source=self.store.health()["mode"], await_open=self.await_open)
        r.limits_json = dict(self.limits)
        r.versions_json = {k: v.version for k, v in self.sym.items()}
        r.updated_ms = now_ms()

    def next_seq(self) -> int:
        self.es["seq"] += 1
        return self.es["seq"]

    def _event(self, s: Session, kind: str, payload: dict) -> None:
        s.add(EngineEvent(seq=self.next_seq(), kind=kind, payload=payload, wall_ms=now_ms()))

    def _audit(self, s: Session, actor: str, action: str, entity: str | None = None, before=None, after=None,
               reason: str | None = None, ip: str | None = None) -> None:
        s.add(AuditLog(t_ms=now_ms(), actor=actor, action=action, entity=entity, before_json=before,
                       after_json=after, reason=reason, ip=ip))

    def _alert(self, s: Session, severity: str, kind: str, message: str, dedupe_s: float = 30.0) -> None:
        key = f"{kind}"
        t = time.monotonic()
        if t - self.alert_last.get(key, -1e9) < dedupe_s:
            return
        self.alert_last[key] = t
        a = Alert(t_ms=now_ms(), severity=severity, kind=kind, message=message)
        s.add(a)
        s.flush()
        self.out.append(("admin", "alert", {"id": a.id, "t_ms": a.t_ms, "severity": severity, "kind": kind,
                                             "message": message, "acked": False}))

    # ------------------------------------------------------------------ bootstrap / startup
    def bootstrap(self) -> None:
        """Create schema, house capital and opening inventory when the DB is empty; otherwise restore."""
        init_db()
        with SessionLocal() as s:
            es = s.get(EngineState, 1)
            if es is None:
                self._bootstrap_new(s)
                s.commit()
            else:
                self._load_state(s)
                self.es["status"] = "running" if settings.autoplay else "paused"
                self.es["speed"] = self.es["speed"] or settings.default_speed
                changed = self.session_open.get("source", "replay") != self.store.health()["mode"]
                if changed:
                    self._switch_session(s, 0, "source changed", restart=True)
                if self.store.streaming:
                    self.await_open = changed or self.session_open.get("await_open", True)
                    self.es.update(idx=0, speed=1, status="running", session_order=[0])
                # session indexes may reference sessions that no longer exist (data changed)
                if any(i >= len(self.store.sessions) for i in self.es["session_order"]) or not self.es["session_order"]:
                    self.es["session_order"] = list(range(len(self.store.sessions)))
                    self.es["session_no"] = 0
                    self.es["idx"] = self.store.preroll
                if os.environ.get("MAX_ORDERS_PER_MIN"):      # explicit env wins over the stored value (documented)
                    self.limits["max_user_orders_per_min"] = int(settings.max_orders_per_min)
                # open markouts of the previous process can no longer be completed
                for m in s.execute(select(TradeMarkout).where(TradeMarkout.final == False)).scalars():  # noqa: E712
                    m.final = True
                self._save_state(s)
                s.commit()
            if self.holder and self.es.get("active_model"):
                ok, msg = self.holder.load(self.es["active_model"])
                if not ok:
                    log.warning("active model not loaded: %s", msg)
                    self.es["quoter_mode"] = "rule"
        with SessionLocal() as s:
            self._seed_quotes(s)
        self.ready = True

    def _perm(self, seed: int) -> list[int]:
        order = list(range(len(self.store.sessions)))
        random.Random(seed).shuffle(order)
        return order

    def _bootstrap_new(self, s: Session) -> None:
        ledger.clear_cache()
        order = self._perm(settings.replay_seed)
        lim = default_limits(self.store)
        for sym in SYMBOLS:
            s.add(HouseInventory(symbol=sym, qty=ZERO, value=ZERO))
        s.add(HouseState(id=1, cash=ZERO))
        s.add(EngineState(id=1, run_id=1, run_seed=settings.replay_seed, session_order=order, session_no=0,
                          idx=self.store.preroll, speed=1 if self.store.streaming else settings.default_speed,
                          status="running" if settings.autoplay or self.store.streaming else "paused", quoter_mode="rule",
                          kill_switch=False, news_on=True, engine_seq=0, acc_json={}, limits_json=lim,
                          versions_json={}, session_open_json={}, updated_ms=now_ms()))
        s.flush()
        self._load_state(s)
        sess = self.sess
        for sym in SYMBOLS:
            m = self.store.mid_at(sess, sym, self.es["idx"])
            self.acc["last_mid"][sym] = d(m) if m is not None else d(INSTRUMENTS[sym].start_mid)
        cap = d(settings.capital0)
        hs = s.get(HouseState, 1)
        hs.cash = cap
        jid = ledger.post(s, "DEPOSIT", [("HOUSE:CASH", cap, ZERO), ("HOUSE:CAPITAL", ZERO, cap)],
                          ref_type="capital", ref_id="initial", run_id=1)
        s.add(CapitalEvent(t_ms=now_ms(), type="deposit", amount=cap, admin="system", reason="initial capital",
                           journal_id=jid))
        self.acc["deposits"] = ZERO  # the initial capital is the baseline, not a "deposit"
        # opening inventory = a restock at market ask * (1 + fee)
        for sym in SYMBOLS:
            row = self.store.row(sess, sym, self.es["idx"])
            if row is None:
                continue
            target = floor_step(self.L("max_inventory", sym) * self.L("target_pct"), INSTRUMENTS[sym].lot)
            self._do_restock(s, sym, target, "opening", self._rowd(sym, row))
        self.session_open = {"equity": str(self._equity(s)), "deposits": "0"}
        self._save_state(s)
        s.flush()

    def _rowd(self, sym: str, row) -> dict:
        t = INSTRUMENTS[sym].tick
        b0, a0 = d(row[0]).quantize(t), d(row[1]).quantize(t)
        return {"bid": b0, "ask": a0, "bq": d(row[2]), "aq": d(row[3]), "mid": (b0 + a0) / 2}

    def _seed_quotes(self, s: Session) -> None:
        """Build the first quote for every symbol (no persistence)."""
        self._step_quotes(s, {}, first=True)
        s.rollback()

    # ------------------------------------------------------------------ accounting views
    def _equity(self, s: Session | None = None) -> Decimal:
        own = s is None
        if own:
            s = SessionLocal()
        try:
            cash = s.get(HouseState, 1).cash
            tot = cash
            for hi in s.execute(select(HouseInventory)).scalars():
                tot += hi.qty * self.acc["last_mid"].get(hi.symbol, ZERO)
            return tot
        finally:
            if own:
                s.close()

    def net_attr(self) -> Decimal:
        a = self.acc
        return a["spread"] + a["inv_effect"] + a["fees"] - a["restock_cost"]

    def ledger_net(self, s: Session) -> Decimal:
        bal, _ = ledger.balances(s)
        eq = bal.get("HOUSE:CASH", ZERO)
        for sym in SYMBOLS:
            eq += bal.get(f"HOUSE:INVENTORY_UNITS:{sym}", ZERO) * self.acc["last_mid"].get(sym, ZERO)
        return eq + bal.get("HOUSE:CAPITAL", ZERO)  # capital has a credit balance (negative in dr-cr terms)

    def unexplained(self, s: Session) -> Decimal:
        return self.ledger_net(s) - self.acc["seam"] - self.net_attr()

    # ------------------------------------------------------------------ inventory operations (restock/destock)
    def _do_restock(self, s: Session, sym: str, qty: Decimal, kind: str, row: dict) -> dict | None:
        inst = INSTRUMENTS[sym]
        qty = floor_step(qty, inst.lot)
        if qty <= 0:
            return None
        hs, inv = s.get(HouseState, 1), s.get(HouseInventory, sym)
        fee_r = self.L("restock_fee_bp") / BP
        ask = row["ask"]
        cost = q8(qty * ask * (1 + fee_r))
        if hs.cash - cost < (ZERO if kind == "opening" else self.L("min_cash")):
            return None
        if inv.qty + qty > self.L("max_inventory", sym) and kind != "opening":
            return None
        mid = self.mark(sym)
        jid = ledger.post(s, "OPENING" if kind == "opening" else "RESTOCK",
                          [(f"HOUSE:INVENTORY_VALUE:{sym}", cost, ZERO), ("HOUSE:CASH", ZERO, cost),
                           (f"HOUSE:INVENTORY_UNITS:{sym}", qty, ZERO), (f"MARKET:UNITS:{sym}", ZERO, qty)],
                          ref_type="restock", ref_id=sym, run_id=self.es["run_id"], replay_ts_ms=self.hist_ts())
        hs.cash -= cost
        inv.qty += qty
        inv.value += cost
        attr = q8(cost - qty * mid)
        self.acc["restock_cost"] += attr
        if kind == "opening":
            self.acc["opening_cost"] += attr
        fee_amt = q8(qty * ask * fee_r)
        s.add(RestockEvent(t_ms=now_ms(), symbol=sym, kind=kind, qty=qty, price=ask, fee=fee_amt, cost=cost,
                           attribution_cost=attr, journal_id=jid, run_id=self.es["run_id"]))
        self._event(s, kind.upper(), {"symbol": sym, "qty": str(qty), "ask": str(ask), "cost": str(cost)})
        return {"kind": kind, "symbol": sym, "qty": qty, "price": ask, "fee": fee_amt, "cost": cost}

    def _do_destock(self, s: Session, sym: str, qty: Decimal, row: dict) -> dict | None:
        inst = INSTRUMENTS[sym]
        hs, inv = s.get(HouseState, 1), s.get(HouseInventory, sym)
        qty = min(floor_step(qty, inst.lot), inv.qty)
        if qty <= 0:
            return None
        fee_r = self.L("restock_fee_bp") / BP
        bid = row["bid"]
        proceeds = q8(qty * bid * (1 - fee_r))
        cost_out = inv.value if qty == inv.qty else q8(inv.value * qty / inv.qty)
        pnl = proceeds - cost_out
        entries = [("HOUSE:CASH", proceeds, ZERO), (f"HOUSE:INVENTORY_VALUE:{sym}", ZERO, cost_out),
                   (f"HOUSE:INVENTORY_UNITS:{sym}", ZERO, qty), (f"MARKET:UNITS:{sym}", qty, ZERO)]
        entries.append(("HOUSE:TRADING_PNL", ZERO if pnl >= 0 else -pnl, pnl if pnl >= 0 else ZERO))
        jid = ledger.post(s, "DESTOCK", entries, ref_type="destock", ref_id=sym, run_id=self.es["run_id"],
                          replay_ts_ms=self.hist_ts())
        hs.cash += proceeds
        inv.qty -= qty
        inv.value -= cost_out
        mid = self.mark(sym)
        attr = q8(qty * mid - proceeds)
        self.acc["restock_cost"] += attr
        s.add(RestockEvent(t_ms=now_ms(), symbol=sym, kind="destock", qty=qty, price=bid,
                           fee=q8(qty * bid * fee_r), cost=proceeds, attribution_cost=attr, journal_id=jid,
                           run_id=self.es["run_id"]))
        self._event(s, "DESTOCK", {"symbol": sym, "qty": str(qty), "bid": str(bid), "proceeds": str(proceeds)})
        return {"kind": "destock", "symbol": sym, "qty": qty, "price": bid, "cost": proceeds}

    # ------------------------------------------------------------------ quoting
    def news_cfg(self) -> dict:
        """News block of the ACTIVE model card (scope none / disabled for the rule quoter or older cards)."""
        from ..quoter.model import norm_news
        if self.es["quoter_mode"] == "model" and self.holder.loaded:
            return norm_news(self.holder.quoter.card)
        return norm_news({})

    def news_status(self) -> dict:
        c = self.news_cfg()
        return {"enabled": c["enabled"], "scope": c["scope"], "on": bool(c["enabled"] and self.es["news_on"])}

    def _news_for(self, sym: str) -> dict:
        """5 raw news features at the replay clock (see engine/newsfeat.py); zeros + has_news=0 when news is off/disabled."""
        from ..instruments import SYMBOLS
        from ..market.demo import STEP_MS
        from .newsfeat import ZERO, step_features
        nc = self.news_cfg()
        if not self.es["news_on"] or not nc["enabled"]:
            return {**ZERO, "news_on": 0}
        if not self.store.synthetic:
            matched = sym == "BTC" and nc["scope"] == "matched" and nc["backend"] == "finbert"
            visible = self.btc_news if matched else []
            return {**step_features(self.hist_ts(), visible, delay_ms=0), "news_on": 1}
        key = (self.sess.label, self.es["session_no"], nc["scope"])
        if getattr(self, "_news_key", None) != key:           # market-wide: all symbols feed ONE stream (as in training)
            self._news_ev = {}
            self._news_key = key
        ck = sym if nc["scope"] == "matched" else "*"
        if ck not in self._news_ev:
            syms = [sym] if nc["scope"] == "matched" else list(SYMBOLS)
            self._news_ev[ck] = [(n["idx"] * STEP_MS, n["score"]) for s_ in syms
                                 for n in self.store.news_items(self.sess, s_, self.es["session_no"])]
        return {**step_features(self.es["idx"] * STEP_MS, self._news_ev[ck]), "news_on": 1}

    def quote_state(self, sym: str, rd: dict, window: bool = False) -> dict:
        i = self.es["idx"]
        f, _ = self.store.features(self.sess, sym, i, 0)
        zmax = self.L("max_inventory", sym)
        inv = self._house_qty(sym)
        cap = d(settings.capital0)
        hs_cash = self._house_cash()
        nf = self._news_for(sym)
        st = {"top_depth_units": float((rd["bq"] + rd["aq"]) / self.inst(sym).base_size),
              "mid": float(rd["mid"]), "spread_bp": float(f[0]), "imbalance": float(f[1]),
              "micro_minus_mid_bp": float(f[2]), "ret_10s_bp": float(f[3]), "ret_1m_bp": float(f[4]),
              "ret_5m_bp": float(f[5]), "vol_1m_bp": float(f[6]), "flow_imbalance_10s": float(f[7]),
              "inventory_norm": float(inv / zmax) if zmax > 0 else 0.0,
              "cash_norm": float(max(0, min(2, hs_cash / cap))), "target_norm": float(self.L("target_pct")), **nf}
        why = self.store.window_degraded(self.sess, sym)
        if why:
            st["degraded"] = why
        elif window:
            import numpy as np
            length = self.holder.quoters[sym].L
            names, win = self.store.model_window(self.sess, sym, i, length)
            if len(win) != length or not np.isfinite(win).all():
                st["degraded"] = "warming up after start or gap"
                return st
            st["ts_ms"] = self.hist_ts()
            st["window_ts_ms"] = list(range(self.hist_ts() - (length-1)*500, self.hist_ts()+1, 500))
            prev = self.sym[sym].live
            st["previous_quote"] = (prev.model_info.get("private", [0.0]*6) if prev and
                                    prev.model_info.get("version") == self.holder.version else [0.0]*6)
            st["window"] = win.tolist()
            st["feature_names"] = names
        return st

    def _house_qty(self, sym: str) -> Decimal:
        return self._hq[sym] if hasattr(self, "_hq") and sym in self._hq else ZERO

    def _house_cash(self) -> Decimal:
        return self._hcash if hasattr(self, "_hcash") else ZERO

    def _refresh_house_cache(self, s: Session) -> None:
        self._hq = {hi.symbol: hi.qty for hi in s.execute(select(HouseInventory)).scalars()}
        self._hcash = s.get(HouseState, 1).cash

    def _build_quote(self, s: Session, sym: str, rd: dict | None, model_res: dict | None, data_age: int) -> QuoteRec:
        inst = INSTRUMENTS[sym]
        ss = self.sym[sym]
        idx = self.es["idx"]
        wall = now_ms()
        adj: list[str] = []
        halted, halt_reason = False, None
        if not self.feed_ok():
            halted, halt_reason = True, "stale or disconnected feed"
        elif self.es["kill_switch"]:
            halted, halt_reason = True, "kill switch"
        elif self.es["risk_halt"]:
            halted, halt_reason = True, self.es["risk_halt"]
        elif sym not in self.sess.data:
            halted, halt_reason = True, f"no market data: {sym} has no replay file in this dataset"
        elif rd is None or data_age > int(self.limits["stale_data_ms"]):
            halted, halt_reason = True, f"stale market data ({data_age} ms)"
        mid_prev = self.mark(sym)
        if rd is None:
            rd = {"bid": mid_prev, "ask": mid_prev, "bq": ZERO, "aq": ZERO, "mid": mid_prev}
        mid = rd["mid"]
        raw: dict = {}
        signals = None
        model_info: dict = {"mode": "rule", "version": self.rule.version, "latency_ms": 0, "fallback_reason": None}
        out = None
        mode = "rule"
        if not halted:
            state = self.quote_state(sym, rd)
            if self.es["quoter_mode"] == "model":
                res = model_res or {"error": "refresh between model steps", "silent": True}
                if "out" in res:
                    out = res["out"]
                    mode = "model"
                    signals = out.get("signals")
                    model_info = {"mode": "model", "private": out["private"], "version": self.holder.version, "latency_ms": res.get("ms", 0),
                                  "fallback_reason": None}
                else:
                    reason = res.get("error", "unknown")
                    if not res.get("silent"):
                        self.fallback_count += 1
                        self.last_fallback_reason = reason
                    mode = "fallback"
                    out = self.foic.predict(state)
                    model_info = {"mode": "fallback", "version": self.foic.version, "latency_ms": res.get("ms", 0),
                                  "fallback_reason": reason}
            else:
                out = self.rule.predict(state)
                model_info = {"mode": "rule", "version": self.rule.version, "latency_ms": 0, "fallback_reason": None}
            raw = {k: float(out[k]) for k in ("center_bp", "half_spread_bp", "bid_split", "ask_split")}
            _nc = self.news_cfg()
            _on = bool(_nc["enabled"] and self.es["news_on"])
            model_info["news"] = {"on": _on, "scope": _nc["scope"], "backend": _nc["backend"],
                                  "has": int(state["has_news"]) if _on else 0, "synthetic": self.store.synthetic,
                                  "vector": {k: state[k] for k in ("news_score", "news_count_30m", "news_mins_since_last", "has_news", "news_max_abs")} if _on else None,
                                  "score": float(state["news_score"]) if _on else None}
            observed = (model_res or {}).get("inputs", state)
            model_info.update(input_ms=self.hist_ts(), inventory_norm=observed["inventory_norm"],
                              cash_norm=observed["cash_norm"], previous_quote=observed.get("previous_quote"),
                              spread_bp=state["spread_bp"], volatility_bp=state["vol_1m_bp"],
                              requested_version=self.holder.version if self.es["quoter_mode"] == "model" else self.rule.version,
                              name=getattr(self.holder.quoter, "name", None) if self.es["quoter_mode"] == "model" else self.rule.name,
                              schema_hash=getattr(self.holder.quoter, "schema_hash", None) if mode == "model" else None)
            self.meters["inference_ms"] = float(model_info.get("latency_ms") or 0)
        valid_until = wall + int(min(2 * STEP_S * 1000 / max(1, self.es["speed"]), QUOTE_MAX_AGE_MS))
        bids: list[Level] = []
        asks: list[Level] = []
        if not halted and out is not None:
            zmax, zmin = self.L("max_inventory", sym), self.L("min_inventory", sym)
            Z, K = self._house_qty(sym), self._house_cash()
            maxd = float(self.L("max_distance_bp"))
            mn_hs, mx_hs = float(self.L("min_half_spread_bp")), float(self.L("max_half_spread_bp"))
            mkt_hs_bp = float((rd["ask"] - rd["bid"]) / 2 / mid * BP)
            hs_bp = float(out["half_spread_bp"])
            ctr = float(out["center_bp"])
            if hs_bp != hs_bp or ctr != ctr:
                hs_bp, ctr = mn_hs, 0.0
            hs2 = max(mn_hs, min(mx_hs, hs_bp))
            if hs2 != hs_bp:
                adj.append(f"RULE spread bounds: half-spread {hs_bp:.2f} bp set to {hs2:.2f} bp")
            hs_bp = hs2
            target = zmax * self.L("target_pct")
            if self.limits["restock_enabled"] and Z < target:
                floor_bp = float(self.L("restock_fee_bp")) + mkt_hs_bp + float(self.L("restock_margin_bp"))
                if hs_bp < floor_bp:
                    adj.append(f"RULE restock-aware spread floor: half-spread {hs_bp:.2f} bp raised to {floor_bp:.2f} bp "
                               f"(stock {fs(Z)} below target {fs(target)})")
                    hs_bp = floor_bp
            if hs_bp > maxd:
                adj.append(f"RULE max_distance: half-spread {hs_bp:.2f} bp clipped to {maxd:.2f} bp")
                hs_bp = maxd
            room = max(0.0, maxd - hs_bp)
            c2 = max(-room, min(room, ctr))
            if abs(c2 - ctr) > 1e-9:
                adj.append(f"RULE max_distance: centre {ctr:+.2f} bp clipped to {c2:+.2f} bp")
            ctr = c2
            tick = inst.tick
            bid1 = floor_step(mid * (1 + d(round(ctr - hs_bp, 6)) / BP), tick)
            ask1 = ceil_step(mid * (1 + d(round(ctr + hs_bp, 6)) / BP), tick)
            if ask1 - bid1 < tick:
                ask1 = bid1 + tick
            step = max(tick, ceil_step(mid * d(round(hs_bp * 0.5, 6)) / BP, tick))
            bid2, ask2 = bid1 - step, ask1 + step
            lo = floor_step(mid * (1 - d(round(maxd, 6)) / BP), tick)
            hi = ceil_step(mid * (1 + d(round(maxd, 6)) / BP), tick)
            bid2, ask2 = max(bid2, lo), min(ask2, hi)
            bid2, ask2 = min(bid2, bid1 - tick), max(ask2, ask1 + tick)
            # sizes
            base = inst.base_size
            ask_total = min(base, max(ZERO, Z - zmin))
            if zmin > 0 and Z < zmin * Decimal("1.3"):
                ask_total = min(ask_total, base * max(Decimal("0.1"), (Z - zmin) / (zmin * Decimal("0.3"))))
            bid_taper = ONE
            soft = zmax * Decimal("0.7")
            if Z > soft and zmax > soft:
                bid_taper = max(Decimal("0.1"), ONE - (Z - soft) / (zmax - soft) * Decimal("0.9"))
            bid_total = min(base * bid_taper, max(ZERO, zmax - Z))
            if Z >= zmax:
                adj.append(f"RULE inventory limit: stock {fs(Z)} at max {fs(zmax)}, bids withdrawn (asks only)")
            elif bid_taper < 1:
                adj.append(f"RULE inventory taper: bid size scaled to {float(bid_taper):.2f} of base (stock {fs(Z)} of {fs(zmax)})")
            if Z <= zmin:
                adj.append(f"RULE inventory floor: stock {fs(Z)} at minimum {fs(zmin)}, asks withdrawn (bids only)")
            cash_cap = max(ZERO, (K - self.L("min_cash")) / bid1) if bid1 > 0 else ZERO
            if cash_cap < bid_total:
                adj.append(f"RULE cash cap: bid size cut from {fs(bid_total)} to {fs(cash_cap)} (house cash {fs(K, 2)})")
                bid_total = cash_cap
            bid_total, ask_total = floor_step(bid_total, inst.lot), floor_step(ask_total, inst.lot)
            if mode == "model":      # the policy's own inventory risk layer (ai_models README): respect it
                if out.get("bid_enabled") is False and bid_total > 0:
                    adj.append("MODEL output bid_enabled=false: bids withdrawn")
                    bid_total = ZERO
                if out.get("ask_enabled") is False and ask_total > 0:
                    adj.append("MODEL output ask_enabled=false: asks withdrawn")
                    ask_total = ZERO
            bsp = max(0.0, min(1.0, float(out["bid_split"])))
            asp = max(0.0, min(1.0, float(out["ask_split"])))
            if bsp != float(out["bid_split"]) or asp != float(out["ask_split"]):
                adj.append("RULE splits clamped to [0,1]")
            b1 = floor_step(bid_total * d(bsp), inst.lot)
            a1 = floor_step(ask_total * d(asp), inst.lot)
            b2, a2 = bid_total - b1, ask_total - a1
            for px, sz, lst in ((bid1, b1, bids), (bid2, b2, bids), (ask1, a1, asks), (ask2, a2, asks)):
                if sz > 0 and px > 0:
                    lst.append(Level(px, sz, sz))
            if not adj:
                adj.append("All risk checks passed, no changes")
        elif halted:
            adj.append(f"RULE halted: {halt_reason}")
        rec = QuoteRec(version=0, symbol=sym, mid=mid, bids=bids, asks=asks, mode=mode, halted=halted,
                       halt_reason=halt_reason, created_wall=wall, valid_until=valid_until,
                       hist_ts=self.hist_ts(), market={k: str(v) for k, v in rd.items()}, raw=raw, adjustments=adj,
                       signals=signals, model_info=model_info, run_id=self.es["run_id"],
                       session_no=self.es["session_no"], idx=idx)
        rec.posted_bids = [(lv.price, lv.size) for lv in bids]
        rec.posted_asks = [(lv.price, lv.size) for lv in asks]
        return rec

    @staticmethod
    def _qhash(rec: QuoteRec, use_remaining: bool) -> str:
        key = [[str(lv.price), str(lv.remaining if use_remaining else lv.size)] for lv in rec.bids], \
              [[str(lv.price), str(lv.remaining if use_remaining else lv.size)] for lv in rec.asks], rec.halted, rec.mode
        return hashlib.sha1(_dumps(key).encode()).hexdigest()[:16]

    def _install_quote(self, sym: str, rec: QuoteRec) -> bool:
        """Version only when the visible quote changed. Returns True if a new version was created."""
        ss = self.sym[sym]
        rec.hash = self._qhash(rec, False)
        live = ss.live
        if live is not None and live.hash and self._qhash(live, True) == rec.hash and live.mid == rec.mid:
            live.hist_ts = rec.hist_ts
            live.valid_until = rec.valid_until
            live.market, live.raw, live.adjustments = rec.market, rec.raw, rec.adjustments
            live.signals, live.model_info, live.idx = rec.signals, rec.model_info, rec.idx
            return False
        if live is not None:
            live.superseded_wall = rec.created_wall
        ss.version += 1
        rec.version = ss.version
        ss.live = rec
        ss.ring[rec.version] = rec
        while len(ss.ring) > RING:
            ss.ring.popitem(last=False)
        return True

    # ------------------------------------------------------------------ the replay step
    def _rows(self) -> dict[str, dict | None]:
        sess, i = self.sess, self.es["idx"]
        out = {}
        for sym in SYMBOLS:
            row = self.store.row(sess, sym, i)
            out[sym] = self._rowd(sym, row) if row is not None else None
        return out

    def _step_quotes(self, s: Session, model_results: dict, first: bool = False) -> None:
        self._refresh_house_cache(s)
        rows = self._rows()
        for sym in SYMBOLS:
            has = sym in self.sess.data
            age = self.store.data_age_ms(self.sess, sym, self.es["idx"]) if has else 0
            if first and rows[sym] is not None:
                self.acc["last_mid"].setdefault(sym, rows[sym]["mid"])
            rec = self._build_quote(s, sym, rows[sym], model_results.get(sym), age)
            if has:      # symbols with no replay file do not count as "stale" data
                first_sym = next(x for x in SYMBOLS if x in self.sess.data)
                self.meters["data_age_ms"] = age if sym == first_sym else max(self.meters["data_age_ms"], age)
            new = self._install_quote(sym, rec)
            ss = self.sym[sym]
            self.decision_log[sym] = {"raw": rec.raw, "adjustments": rec.adjustments, "signals": rec.signals,
                                      "model": rec.model_info, "market": rec.market}
            if self.feed_id and not first and has and not rec.halted:
                telemetry.decision(s, self, rec)
            if rec.halted and rec.halt_reason and rec.halt_reason.startswith("stale"):
                self._alert(s, "warn", f"stale_data_{sym}", f"{sym}: {rec.halt_reason}; quotes withdrawn")

    async def _gather_model(self) -> dict:
        if not self.feed_ok() or self.es["kill_switch"] or self.es["risk_halt"] or self.es["quoter_mode"] != "model":
            return {}
        res: dict[str, dict] = {}
        if not self.holder.loaded:
            return {sym: {"error": "model not loaded"} for sym in SYMBOLS}
        futs, inputs = {}, {}
        next_idx = self.es["idx"] + 1
        sess = self.sess
        if next_idx >= sess.n:
            return {}
        saved = self.es["idx"]
        self.es["idx"] = next_idx
        try:
            for sym in SYMBOLS:
                row = self.store.row(sess, sym, next_idx)
                if row is None:
                    continue
                if self.holder.trained_for and sym not in self.holder.trained_for:
                    res[sym] = {"error": f"model was trained on {'/'.join(sorted(self.holder.trained_for))} only; "
                                         f"rule quoter used for {sym}", "ms": 0.0, "silent": True}
                    continue
                if self.holder.busy(sym):       # a previous (timed-out) inference is still running: do not pile up threads
                    res[sym] = {"error": "model busy: previous inference still running", "ms": 0.0}
                    continue
                st = self.quote_state(sym, self._rowd(sym, row), window=True)
                if st.get("degraded"):          # no training-parity feature window: never feed the model a reduced/mean-filled one
                    res[sym] = {"error": f"feature window degraded: {st['degraded']}", "ms": 0.0}
                    continue
                inputs[sym] = {key: st[key] for key in ("inventory_norm", "cash_norm", "ts_ms", "previous_quote")}
                futs[sym] = asyncio.wrap_future(self.holder.submit(sym, st))
        finally:
            self.es["idx"] = saved
        t0 = time.perf_counter()
        timeout = float(self.limits["model_timeout_ms"]) / 1000.0
        if futs:
            await asyncio.wait(list(futs.values()), timeout=timeout)
        ms = (time.perf_counter() - t0) * 1000
        for sym, f in futs.items():
            if not f.done():
                res[sym] = {"error": f"model timeout > {int(timeout * 1000)} ms", "ms": ms}
                f.cancel()
                continue
            try:
                out, call_ms = f.result()
                bad = self.holder.validate(out)
                res[sym] = {"error": bad, "ms": call_ms} if bad else {"out": out, "ms": call_ms, "inputs": inputs[sym]}
            except Exception as e:  # noqa: BLE001
                res[sym] = {"error": f"model error: {e}", "ms": ms}
        return res

    def step_sync(self, s: Session, model_results: dict | None = None) -> None:
        """One 500 ms replay step. Runs inside a single transaction."""
        t0 = time.perf_counter()
        model_results = model_results or {}
        st = self.es
        sess = self.sess
        st["idx"] += 1
        rolled = False
        if not self.store.streaming and st["idx"] >= sess.n - 1:
            self._switch_session(s, st["session_no"] + 1, "session end")
            rolled = True
            sess = self.sess
        rows = self._rows()
        self._refresh_house_cache(s)
        if not rolled:
            for sym in SYMBOLS:
                if rows[sym] is None:
                    continue
                prev = self.acc["last_mid"].get(sym)
                if prev is not None:
                    self.acc["inv_effect"] += self._house_qty(sym) * (rows[sym]["mid"] - prev)
                self.acc["last_mid"][sym] = rows[sym]["mid"]
        # mark-outs
        self._process_markouts(s)
        # daily loss limit
        self._check_daily_loss(s)
        # restock / destock
        if not st["kill_switch"] and not st["risk_halt"]:
            for sym in SYMBOLS:
                if rows[sym] is None:
                    continue
                ss = self.sym[sym]
                cd = int(self.limits["restock_cooldown_s"]) * 2
                if st["idx"] - ss.last_restock_idx < cd:
                    continue
                zmax = self.L("max_inventory", sym)
                Z = self._house_qty(sym)
                tgt = zmax * self.L("target_pct")
                if self.limits["restock_enabled"] and Z < tgt * Decimal("0.5"):
                    r = self._do_restock(s, sym, tgt - Z, "restock", rows[sym])
                    if r:
                        ss.last_restock_idx = st["idx"]
                        self._refresh_house_cache(s)
                        self._alert(s, "info", f"restock_{sym}", f"Restocked {fs(r['qty'])} {sym} at {fs(r['price'])}",
                                    dedupe_s=5)
                elif Z > zmax * Decimal("0.85"):
                    r = self._do_destock(s, sym, Z - zmax * Decimal("0.6"), rows[sym])
                    if r:
                        ss.last_restock_idx = st["idx"]
                        self._refresh_house_cache(s)
        # quotes
        self._step_quotes(s, model_results)
        # resting limit orders (before any market order queued after this step)
        self._match_resting(s)
        # periodic snapshots / checks
        if (self.hist_ts() // 500 if self.store.streaming else st["idx"]) % 120 == 0:
            self._snapshot(s)
        self._save_state(s)
        self.meters["step_ms"] = (time.perf_counter() - t0) * 1000

    def _check_daily_loss(self, s: Session) -> None:
        if self.es["risk_halt"]:
            return
        eq = self._equity(s)
        deps = d(self.session_open.get("deposits", "0"))
        daily = eq - d(self.session_open["equity"]) - (self.acc["deposits"] - deps)
        lim = self.L("max_daily_loss")
        self._daily_pnl = daily
        if daily < -lim:
            self.es["risk_halt"] = "daily loss limit"
            self._alert(s, "critical", "daily_loss", f"Daily loss {fs(daily, 2)} exceeded limit -{fs(lim, 2)}; quoting halted",
                        dedupe_s=1)
            self._event(s, "HALT", {"reason": "daily loss", "daily_pnl": str(daily)})
        cash = s.get(HouseState, 1).cash
        if cash < self.L("low_cash_alert_level"):
            self._alert(s, "warn", "low_cash", f"House cash {fs(cash, 2)} below alert level", dedupe_s=120)

    def _snapshot(self, s: Session) -> None:
        eq = self._equity(s)
        inv_val = sum((self._house_qty(sym) * self.mark(sym) for sym in SYMBOLS), ZERO)
        snap = PnlSnapshot(run_id=self.es["run_id"], session_no=self.es["session_no"], display_ts_ms=self.display_ts(),
                           wall_ms=now_ms(), spread=self.acc["spread"], inv_effect=self.acc["inv_effect"],
                           fees=self.acc["fees"], restock_cost=self.acc["restock_cost"], seam=self.acc["seam"],
                           net=self.net_attr(), equity=eq, inv_value=inv_val,
                           inv_json={sym: str(self._house_qty(sym)) for sym in SYMBOLS})
        s.add(snap)
        self.out.append(("admin", "pnl_tick", {"t": snap.wall_ms, "net_profit": fs(snap.net),
                                                "inventory": fs(inv_val), "equity": fs(eq)}))

    # ------------------------------------------------------------------ session switching (seam)
    def _switch_session(self, s: Session, new_no: int, reason: str, restart: bool = False) -> None:
        st = self.es
        # 1. expire open limit orders (day orders) / cancel on restart
        n = 0
        for o in s.execute(select(Order).where(Order.type == "LIMIT", Order.status.in_(ACTIVE))).scalars():
            self._close_order(s, o, "cancelled" if restart else "expired",
                              "REPLAY_RESTART" if restart else "SESSION_END",
                              "Replay restarted" if restart else "Day order expired at session end")
            n += 1
        # 2. reposition
        if restart:
            st["run_id"] += 1
            st["run_seed"] = settings.replay_seed
            st["session_order"] = self._perm(st["run_seed"])
            st["session_no"] = 0
        else:
            st["session_no"] = new_no
        st["idx"] = self.store.preroll
        for sym in SYMBOLS:
            self.sym[sym].last_restock_idx = -10**9
        self.pending_markouts.clear()
        for m in s.execute(select(TradeMarkout).where(TradeMarkout.final == False)).scalars():  # noqa: E712
            m.final = True
        if self.holder is not None:
            self.holder.reset()           # per-instrument rolling model state must not leak across days/runs
        self._rebase(s)
        if self.feed_id:
            telemetry.begin(s, self)
        for sym in SYMBOLS:
            ss = self.sym[sym]
            if ss.live:
                ss.live.superseded_wall = now_ms()
        self._event(s, "RESTART" if restart else "SESSION_CLOSE", {"reason": reason, "run": st["run_id"],
                                                                      "session_no": st["session_no"], "expired": n})
        self._alert(s, "info", "session", f"New session: {self.session_label()} (opening gap excluded from P&L)", dedupe_s=0)
        self.out.append(("market", "clock", self.clock_dict()))
        self.out.append(("market", "resync", {}))

    def _rebase(self, s):
        st = self.es
        # 3. rebase cost basis to the new opening mid (SESSION_CLOSE journal); seam excluded from P&L
        sess = self.sess
        for sym in SYMBOLS:
            row = self.store.row(sess, sym, st["idx"])
            if row is None:
                continue
            m_new = self._rowd(sym, row)["mid"]
            m_old = self.acc["last_mid"].get(sym, m_new)
            hi = s.get(HouseInventory, sym)
            delta = q8(hi.qty * (m_new - m_old))
            entries = []
            if delta != 0 and hi.qty > 0:
                entries += [(f"HOUSE:INVENTORY_VALUE:{sym}", delta if delta > 0 else ZERO, -delta if delta < 0 else ZERO),
                            ("HOUSE:ROLLOVER_REVAL", -delta if delta < 0 else ZERO, delta if delta > 0 else ZERO)]
                hi.value += delta
                self.acc["seam"] += delta
            for h in s.execute(select(Holding).where(Holding.symbol == sym, Holding.qty > 0)).scalars():
                du = q8(h.qty * (m_new - m_old))
                if du != 0:
                    uid = h.user_id
                    entries += [(f"USER:{uid}:HOLDINGS_COST", du if du > 0 else ZERO, -du if du < 0 else ZERO),
                                ("SYSTEM:ROLLOVER_REVAL_USERS", -du if du < 0 else ZERO, du if du > 0 else ZERO)]
                    h.cost += du
            if entries:
                ledger.post(s, "SESSION_CLOSE", entries, ref_type="session", ref_id=f"{st['run_id']}:{st['session_no']}",
                            run_id=st["run_id"], replay_ts_ms=self.hist_ts())
            self.acc["last_mid"][sym] = m_new
        self._refresh_house_cache(s)
        self.session_open = {"equity": str(self._equity(s)), "deposits": str(self.acc["deposits"])}
        if st["risk_halt"] and "daily loss" in st["risk_halt"]:
            st["risk_halt"] = None

    def cmd_source(self, s, admin, store, reason):
        old = self.store
        self.store = store
        self.await_open = store.streaming
        self.es.update(status="running", speed=1)
        self._switch_session(s, 0, "source changed", restart=True)
        self._audit(s, admin, "market_source", "engine", old.health(), store.health(), reason)
        self._rebuild_now(s)
        return old

    def session_label(self) -> str:
        return f"Day {self.es['session_no'] + 1} (run {self.es['run_id']})"

    def clock_dict(self) -> dict:
        ms = self.market_status()
        status = "halted" if ms == "halted" else ("paused" if self.es["status"] != "running" else "running")
        health = self.store.health()
        if not self.store.streaming and not any(self._rows().values()):
            health.update(status="gap", healthy=False, synchronised=False)
        return {"feed": {**health, "healthy": health["healthy"] and self.feed_ok()},
                "market_ts_ms": self.hist_ts() or None, "display_ts_ms": self.display_ts(), "session_label": self.session_label(), "status": status,
                "speed": self.es["speed"], "market_open": ms == "open",
                "data_source": self.store.source_label}

    # ------------------------------------------------------------------ markouts
    def _process_markouts(self, s: Session) -> None:
        if not self.pending_markouts:
            return
        keep = []
        for m in self.pending_markouts:
            if m["run"] != self.es["run_id"] or m["session"] != self.es["session_no"]:
                continue
            if self.es["idx"] < m["due"]:
                keep.append(m)
                continue
            mid = self.store.mid_at(self.sess, m["sym"], m["due"])
            row = s.get(TradeMarkout, (m["fill_id"], m["h"]))
            if row is not None:
                row.final = True
                if mid is not None:
                    md = d(mid)
                    sgn = 1 if m["side"] == "BUY" else -1
                    row.mid_after = md
                    row.markout = q8(sgn * m["qty"] * (m["price"] - md))
        self.pending_markouts = keep

    # ------------------------------------------------------------------ orders
    def _order_dict(self, s: Session, o: Order) -> dict:
        fills = s.execute(select(Fill).where(Fill.order_id == o.id).order_by(Fill.id)).scalars().all()
        inst = INSTRUMENTS[o.symbol]
        avg = (o.notional_filled / o.filled_qty) if o.filled_qty > 0 else None
        return {
            "id": o.id, "symbol": o.symbol, "side": o.side, "type": o.type, "qty": fs(o.qty, inst.qty_dp),
            "limit_price": fs(o.limit_price, inst.price_dp) if o.limit_price is not None else None,
            "status": o.status, "filled_qty": fs(o.filled_qty, inst.qty_dp),
            "avg_price": fs(avg, inst.price_dp) if avg is not None else None, "fee": fs(o.fee, 8 if o.fee else 2),
            "reason_code": o.reason_code, "reason_text": o.reason_text,
            "fills": [{"fill_id": f.id, "level": f.level, "qty": fs(f.qty, inst.qty_dp), "price": fs(f.price, inst.price_dp),
                       "fee": fs(f.fee, 2 if not f.fee else 8)} for f in fills],
            "created_ms": o.created_ms, "updated_ms": o.updated_ms,
        }

    def _o_event(self, s: Session, o: Order, event: str, detail: str = "") -> None:
        s.add(OrderEvent(order_id=o.id, t_ms=now_ms(), event=event, detail=detail))

    def _release_reservations(self, s: Session, o: Order) -> None:
        if o.type != "LIMIT":
            return
        if o.side == "BUY" and o.reserved_amount > 0:
            acct = s.get(Account, o.user_id)
            acct.reserved = max(ZERO, acct.reserved - o.reserved_amount)
            o.reserved_amount = ZERO
        elif o.side == "SELL":
            rem = o.qty - o.filled_qty
            h = s.get(Holding, (o.user_id, o.symbol))
            if h is not None and rem > 0:
                h.reserved_qty = max(ZERO, h.reserved_qty - rem)

    def _close_order(self, s: Session, o: Order, status: str, code: str | None, text: str | None) -> None:
        self._release_reservations(s, o)
        o.status, o.reason_code, o.reason_text, o.updated_ms = status, code, text, now_ms()
        self._o_event(s, o, status, text or "")
        self.out.append(("user", o.user_id, "order_update", self._order_dict(s, o)))
        self._queue_funds(s, o.user_id)

    def _queue_funds(self, s: Session, uid: int) -> None:
        self.out.append(("user", uid, "funds", self.funds_dict(s, uid)))

    def funds_dict(self, s: Session, uid: int) -> dict:
        a = s.get(Account, uid)
        hv = ZERO
        for h in s.execute(select(Holding).where(Holding.user_id == uid, Holding.qty > 0)).scalars():
            hv += h.qty * self.mark(h.symbol)
        hv = q8(hv)
        return {"currency": "VUSD", "cash": fs(a.cash, 2), "reserved": fs(a.reserved, 2),
                "available": fs(a.cash - a.reserved, 2), "holdings_value": fs(hv, 2),
                "total_equity": fs(a.cash + hv, 2), "starting_funds": fs(a.starting_funds, 2)}

    def _ref_prices(self, sym: str, version: int | None):
        ss = self.sym[sym]
        rec = ss.ring.get(version) if version is not None else None
        return rec

    def _gate(self, sym: str):
        """Raise the 409 errors that persist nothing."""
        if self.es["kill_switch"]:
            raise ApiError("KILL_SWITCH", "Trading is stopped by the operator")
        if self.es["risk_halt"]:
            raise ApiError("MARKET_HALTED", "Trading is halted")
        if self.es["status"] != "running":
            raise ApiError("MARKET_PAUSED", "The market is paused")
        rec = self.sym[sym].live
        if not self.feed_ok() or rec is None or rec.halted:
            raise ApiError("MARKET_UNAVAILABLE", "No live quote is available right now")
        return rec

    def _levels_plan(self, rec: QuoteRec, side: str, qty: Decimal, cap: Decimal | None, floor: Decimal | None):
        levels = rec.asks if side == "BUY" else rec.bids
        left = qty
        plan = []
        blocked = False
        for i, lv in enumerate(levels):
            if left <= 0:
                break
            if side == "BUY" and cap is not None and lv.price > cap:
                blocked = True
                break
            if side == "SELL" and floor is not None and lv.price < floor:
                blocked = True
                break
            q = min(lv.remaining, left)
            if q > 0:
                plan.append((i + 1, lv.price, q))
                left -= q
        return plan, left, blocked

    def _tol_bounds(self, side: str, ref_best: Decimal | None, tol_bp: Decimal, limit: Decimal | None):
        cap = floor = None
        if side == "BUY":
            if ref_best is not None:
                cap = ref_best * (1 + tol_bp / BP)
            if limit is not None:
                cap = limit if cap is None else min(cap, limit)
        else:
            if ref_best is not None:
                floor = ref_best * (1 - tol_bp / BP)
            if limit is not None:
                floor = limit if floor is None else max(floor, limit)
        return cap, floor

    def preview(self, s: Session, uid: int, body: dict) -> dict:
        sym = body["symbol"]
        inst = INSTRUMENTS[sym]
        rec = self.sym[sym].live
        side = body["side"]
        qty = floor_step(body["qty"], inst.lot)
        warnings: list[str] = []
        blocking = None
        if rec is None:
            blocking = "MARKET_UNAVAILABLE"
        elif self.es["kill_switch"]:
            blocking = "KILL_SWITCH"
        elif self.es["risk_halt"]:
            blocking = "MARKET_HALTED"
        elif self.es["status"] != "running":
            blocking = "MARKET_PAUSED"
        elif rec.halted or not self.feed_ok():
            blocking = "MARKET_UNAVAILABLE"
        if qty <= 0:
            blocking = blocking or "INVALID_QTY"
        a = s.get(Account, uid)
        h = s.get(Holding, (uid, sym))
        levels_out = []
        est_avg = None
        est_notional = est_fee = ZERO
        filled = ZERO
        if rec is not None and qty > 0:
            ref = rec.best_ask() if side == "BUY" else rec.best_bid()
            tol = d(body["tolerance_bp"]) if body.get("tolerance_bp") is not None else Decimal(25)
            tol = min(tol, self.L("max_tolerance_bp"))
            lim = body.get("limit_price")
            lim = d(lim) if lim is not None else None
            if body["type"] == "LIMIT" and (lim is None or lim <= 0 or (rec.mid > 0 and abs(lim / rec.mid - 1) > Decimal("0.2"))):
                blocking = blocking or "PRICE_OUT_OF_RANGE"
            cap, floor = self._tol_bounds(side, ref, tol, lim if body["type"] == "LIMIT" else None)
            plan, left, blocked = self._levels_plan(rec, side, qty, cap, floor)
            for lvl, px, q in plan:
                levels_out.append({"level": lvl, "price": fs(px, inst.price_dp), "qty": fs(q, inst.qty_dp)})
                filled += q
                est_notional += q * px
            if filled > 0:
                est_avg = est_notional / filled
            est_fee = q8(est_notional * self.L("user_fee_bp") / BP)
            if body["type"] == "MARKET":
                if filled == 0:
                    blocking = blocking or ("TOLERANCE_EXCEEDED" if blocked else "NO_LIQUIDITY")
                elif left > 0:
                    warnings.append(f"Only {fs(filled, inst.qty_dp)} of {fs(qty, inst.qty_dp)} can be filled at the current quote; "
                                    f"the rest would be cancelled ({'price moved beyond your tolerance' if blocked else 'not enough size posted'}).")
            else:
                if filled < qty:
                    warnings.append("Your limit order waits until our price reaches it. It may never fill.")
            if rec and (rec.valid_until - now_ms()) < 300:
                warnings.append("This quote is about to refresh.")
            if side == "BUY":
                worst = (cap if cap is not None else ref) or ZERO
                need = qty * (worst if body["type"] == "LIMIT" else worst) * (1 + self.L("user_fee_bp") / BP)
                if need > a.cash - a.reserved:
                    blocking = blocking or "INSUFFICIENT_FUNDS"
            else:
                if h is None or h.qty <= 0:
                    blocking = blocking or "NO_HOLDINGS"
                elif qty > h.qty - h.reserved_qty:
                    blocking = blocking or "INSUFFICIENT_HOLDINGS"
            if qty > self.L("max_order_qty", sym) or (ref and qty * ref > self.L("max_order_notional")):
                blocking = blocking or "QTY_TOO_LARGE"
        cash_after = a.cash
        hold_after = h.qty if h else ZERO
        if filled > 0:
            if side == "BUY":
                cash_after = a.cash - est_notional - est_fee
                hold_after += filled
            else:
                cash_after = a.cash + est_notional - est_fee
                hold_after -= filled
        return {"quote_version": rec.version if rec else 0, "expires_at_ms": rec.valid_until if rec else now_ms(),
                "est_avg_price": fs(est_avg, inst.price_dp) if est_avg is not None else None,
                "est_notional": fs(est_notional, 2), "est_fee": fs(est_fee, 2),
                "funds_after": fs(cash_after, 2), "holdings_after": fs(hold_after, inst.qty_dp),
                "levels": levels_out, "warnings": warnings, "can_submit": blocking is None,
                "blocking_reason": blocking}

    def cmd_place_order(self, s: Session, uid: int, body: dict, idem_key: str, req_hash: str) -> dict:
        prev = s.execute(select(IdempotencyKey).where(IdempotencyKey.scope == "order", IdempotencyKey.user_id == uid,
                                                      IdempotencyKey.key == idem_key)).scalar_one_or_none()
        if prev is not None:
            if prev.request_hash != req_hash:
                raise ApiError("IDEMPOTENCY_MISMATCH", "This Idempotency-Key was used with a different request")
            return prev.response_json
        sym, side, otype = body["symbol"], body["side"], body["type"]
        inst = INSTRUMENTS[sym]
        wall = now_ms()
        dq = self.order_times[uid]
        while dq and wall - dq[0] > 60_000:
            dq.popleft()
        if len(dq) >= int(self.limits["max_user_orders_per_min"]):
            raise ApiError("RATE_LIMITED", "Too many orders per minute", headers={"Retry-After": "10"})
        rec = self._gate(sym)
        dq.append(wall)
        o = Order(id=str(uuid.uuid4()), user_id=uid, symbol=sym, side=side, type=otype, qty=d(body["qty"]),
                  limit_price=d(body["limit_price"]) if body.get("limit_price") is not None else None,
                  tolerance_bp=d(body.get("tolerance_bp", 25)), status="received", filled_qty=ZERO,
                  quote_version_seen=body.get("quote_version"), idempotency_key=idem_key,
                  engine_seq=self.next_seq(), run_id=self.es["run_id"], session_no=self.es["session_no"],
                  created_ms=wall, updated_ms=wall, replay_ts_ms=self.hist_ts())
        s.add(o)
        s.flush()
        self._o_event(s, o, "received", f"{side} {otype} {body['qty']} {sym}")
        res = self._process_order(s, o, rec)
        s.add(IdempotencyKey(key=idem_key, scope="order", user_id=uid, request_hash=req_hash, response_json=res,
                             created_ms=wall))
        self._event(s, "ORDER", {"order": o.id, "status": o.status, "user": uid})
        self.out.append(("user", uid, "order_update", res))
        self._queue_funds(s, uid)
        return res

    def _reject(self, s: Session, o: Order, code: str, text: str) -> dict:
        o.status, o.reason_code, o.reason_text, o.updated_ms = "rejected", code, text, now_ms()
        self._o_event(s, o, "rejected", f"{code}: {text}")
        return self._order_dict(s, o)

    REJECT_TEXT = {
        "INSUFFICIENT_FUNDS": "Not enough available funds for this order.",
        "INSUFFICIENT_HOLDINGS": "You do not hold enough of this instrument (some may be reserved by open orders).",
        "NO_HOLDINGS": "You do not hold this instrument.",
        "QTY_TOO_LARGE": "Order or resulting position is larger than the allowed limit.",
        "INVALID_QTY": "Quantity is invalid for this instrument.",
        "PRICE_OUT_OF_RANGE": "Limit price is outside the allowed range.",
        "TOLERANCE_EXCEEDED": "The price moved beyond your tolerance.",
        "NO_LIQUIDITY": "Not enough size is posted at this time.",
        "STALE_QUOTE": "The price you saw has expired. Please review the new price.",
    }

    def _process_order(self, s: Session, o: Order, rec: QuoteRec) -> dict:
        sym, side = o.symbol, o.side
        inst = INSTRUMENTS[sym]
        R = lambda code: self._reject(s, o, code, self.REJECT_TEXT[code])  # noqa: E731
        qty = floor_step(o.qty, inst.lot)
        if qty <= 0 or o.qty <= 0:
            return R("INVALID_QTY")
        o.qty = qty
        mid = rec.mid
        ref_px = rec.best_ask() if side == "BUY" else rec.best_bid()
        ref_for_size = ref_px or mid
        if qty > self.L("max_order_qty", sym) or qty * ref_for_size > self.L("max_order_notional"):
            return R("QTY_TOO_LARGE")
        if qty * ref_for_size < inst.min_notional:
            return R("INVALID_QTY")
        lim = o.limit_price
        if o.type == "LIMIT":
            if lim is None or lim <= 0 or abs(lim / mid - 1) > Decimal("0.2"):
                return R("PRICE_OUT_OF_RANGE")
            lim = floor_step(lim, inst.tick) if side == "BUY" else ceil_step(lim, inst.tick)
            o.limit_price = lim
        seen = None
        if o.type == "MARKET":
            seen = self.sym[sym].ring.get(o.quote_version_seen) if o.quote_version_seen is not None else None
            if seen is None:
                return R("STALE_QUOTE")
            if seen.version != rec.version:
                age = o.created_ms - (seen.superseded_wall or o.created_ms)
                if age > QUOTE_MAX_AGE_MS:
                    return R("STALE_QUOTE")
            o.ref_best = seen.best_ask() if side == "BUY" else seen.best_bid()
            if o.ref_best is None:
                return R("NO_LIQUIDITY")
        a = s.get(Account, o.user_id)
        h = s.get(Holding, (o.user_id, sym))
        fee_f = self.L("user_fee_bp") / BP
        tol = min(o.tolerance_bp, self.L("max_tolerance_bp"))
        cap, floor = self._tol_bounds(side, o.ref_best, tol, lim if o.type == "LIMIT" else None)
        if side == "BUY":
            worst = cap if o.type == "MARKET" else lim
            if o.type == "LIMIT" and cap is not None and ref_px is not None:
                worst = lim
            need = q8(qty * worst * (1 + fee_f))
            if need > a.cash - a.reserved:
                return R("INSUFFICIENT_FUNDS")
            held = h.qty if h else ZERO
            if (held + qty) * mid > self.L("max_user_position"):
                return R("QTY_TOO_LARGE")
        else:
            if h is None or h.qty <= 0:
                return R("NO_HOLDINGS")
            if qty > h.qty - h.reserved_qty:
                return R("INSUFFICIENT_HOLDINGS")
        # reservations for limit orders
        if o.type == "LIMIT":
            if side == "BUY":
                o.reserved_amount = need
                a.reserved += need
            else:
                h.reserved_qty += qty
        o.status = "open"
        res = self._execute(s, o, rec, cap_floor=(cap, floor), resting=False)
        return res

    def _execute(self, s: Session, o: Order, rec: QuoteRec, cap_floor, resting: bool) -> dict:
        """Match order against the live quote. Fills at the live level price (never worse than the cap)."""
        sym, side = o.symbol, o.side
        inst = INSTRUMENTS[sym]
        cap, floor = cap_floor
        left = o.qty - o.filled_qty
        hs, inv = s.get(HouseState, 1), s.get(HouseInventory, sym)
        a = s.get(Account, o.user_id)
        h = s.get(Holding, (o.user_id, sym))
        if h is None:
            h = Holding(user_id=o.user_id, symbol=sym, qty=ZERO, reserved_qty=ZERO, cost=ZERO)
            s.add(h)
            s.flush()
        levels = rec.asks if side == "BUY" else rec.bids
        blocked = house_limited = False
        zmin, zmax = self.L("min_inventory", sym), self.L("max_inventory", sym)
        kmin = self.L("min_cash")
        fee_f = self.L("user_fee_bp") / BP
        filled_any = ZERO
        for li, lv in enumerate(levels):
            if not self.feed_ok():
                raise ApiError("MARKET_UNAVAILABLE", "Data expired during execution")
            if left <= 0:
                break
            if side == "BUY" and cap is not None and lv.price > cap:
                blocked = True
                break
            if side == "SELL" and floor is not None and lv.price < floor:
                blocked = True
                break
            q = min(lv.remaining, left)
            if side == "BUY":
                q = min(q, max(ZERO, inv.qty - zmin))
                avail = a.cash if (o.type == "LIMIT" or resting) else a.cash - a.reserved
                q = min(q, floor_step(avail / (lv.price * (1 + fee_f)), inst.lot))
            else:
                q = min(q, max(ZERO, zmax - inv.qty), floor_step(max(ZERO, hs.cash - kmin) / lv.price, inst.lot), h.qty)
            q = floor_step(q, inst.lot)
            if q <= 0:
                if lv.remaining > 0:
                    house_limited = True
                continue
            self._fill_slice(s, o, a, h, hs, inv, rec, li + 1, lv, q)
            left -= q
            filled_any += q
        o.updated_ms = now_ms()
        # final status
        if o.filled_qty >= o.qty:
            o.status = "filled"
            self._release_reservations(s, o)
            o.reserved_amount = ZERO
        elif o.type == "MARKET":
            self._release_reservations(s, o)
            if o.filled_qty > 0:
                o.status = "partly_filled"
                o.reason_code = "TOLERANCE_EXCEEDED" if blocked else "NO_LIQUIDITY"
                o.reason_text = ("Remainder cancelled: price moved beyond your tolerance." if blocked
                                 else "Remainder cancelled: not enough size posted.")
                self._o_event(s, o, "remainder_cancelled", o.reason_code)
            else:
                code = "TOLERANCE_EXCEEDED" if blocked else "NO_LIQUIDITY"
                o.status, o.reason_code, o.reason_text = "rejected", code, self.REJECT_TEXT[code]
                self._o_event(s, o, "rejected", code)
        else:
            o.status = "partly_filled" if o.filled_qty > 0 else "open"
            if not resting:
                self._o_event(s, o, "resting", "Limit order is waiting for our price to reach it")
        if o.status != "open" or not resting:
            pass
        return self._order_dict(s, o)

    def _fill_slice(self, s: Session, o: Order, a: Account, h: Holding, hs: HouseState, inv: HouseInventory,
                    rec: QuoteRec, level_no: int, lv: Level, q: Decimal) -> Fill:
        sym, side, uid = o.symbol, o.side, o.user_id
        inst = INSTRUMENTS[sym]
        price = lv.price
        notional = q8(q * price)
        fee_bp = self.L("user_fee_bp")
        fee = q8(notional * fee_bp / BP)
        mid = rec.mid
        Z0, K0 = inv.qty, hs.cash
        entries: list[tuple[str, Decimal, Decimal]] = []
        if side == "BUY":
            spread = q8(q * (price - mid))
            cost_out = inv.value if q == inv.qty else q8(inv.value * q / inv.qty)
            pnl = notional - cost_out
            entries += [("HOUSE:CASH", notional, ZERO), (f"HOUSE:INVENTORY_VALUE:{sym}", ZERO, cost_out),
                        ("HOUSE:TRADING_PNL", ZERO if pnl >= 0 else -pnl, pnl if pnl >= 0 else ZERO),
                        (f"USER:{uid}:HOLDINGS_COST", notional, ZERO), (f"USER:{uid}:CASH", ZERO, notional),
                        (f"USER:{uid}:HOLDINGS:{sym}", q, ZERO), (f"HOUSE:INVENTORY_UNITS:{sym}", ZERO, q)]
            if a.cash < notional + fee:
                raise ApiError("INSUFFICIENT_FUNDS", "funds changed")
            inv.qty -= q
            inv.value -= cost_out
            hs.cash += notional + fee
            a.cash -= notional + fee
            h.qty += q
            h.cost += notional
            if o.type == "LIMIT":
                rel = min(o.reserved_amount, q8(q * o.limit_price * (1 + fee_bp / BP)))
                o.reserved_amount -= rel
                a.reserved = max(ZERO, a.reserved - rel)
        else:
            spread = q8(q * (mid - price))
            basis_out = h.cost if q == h.qty else q8(h.cost * q / h.qty)
            realised = notional - basis_out
            entries += [(f"HOUSE:INVENTORY_VALUE:{sym}", notional, ZERO), ("HOUSE:CASH", ZERO, notional),
                        (f"USER:{uid}:CASH", notional, ZERO), (f"USER:{uid}:HOLDINGS_COST", ZERO, basis_out),
                        (f"USER:{uid}:REALISED_PNL", ZERO if realised >= 0 else -realised, realised if realised >= 0 else ZERO),
                        (f"HOUSE:INVENTORY_UNITS:{sym}", q, ZERO), (f"USER:{uid}:HOLDINGS:{sym}", ZERO, q)]
            if h.qty < q or hs.cash - notional + fee < 0:
                raise ApiError("NO_LIQUIDITY", "inventory/cash changed")
            inv.qty += q
            inv.value += notional
            hs.cash -= notional - fee
            a.cash += notional - fee
            h.qty -= q
            h.cost -= basis_out
            if o.type == "LIMIT":
                h.reserved_qty = max(ZERO, h.reserved_qty - q)
        if fee != 0:
            entries += [(f"USER:{uid}:FEES_PAID", fee, ZERO), (f"USER:{uid}:CASH", ZERO, fee),
                        ("HOUSE:CASH", fee, ZERO), ("HOUSE:FEES_INCOME", ZERO, fee)]
        if inv.qty < 0 or hs.cash < 0 or a.cash < 0 or h.qty < 0:
            raise ApiError("NO_LIQUIDITY", "negative balance prevented")
        lv.remaining -= q
        self._hq[sym], self._hcash = inv.qty, hs.cash
        self._persist_quote(s, rec)
        f = Fill(order_id=o.id, user_id=uid, symbol=sym, side=side, level=level_no, qty=q, price=price, fee=fee,
                 mid_at_fill=mid, spread_earned=spread, quote_version=rec.version, quote_id=rec.qid,
                 run_id=self.es["run_id"], session_no=self.es["session_no"], hist_ts_ms=self.hist_ts(),
                 display_ts_ms=self.display_ts(), created_ms=now_ms())
        s.add(f)
        s.flush()
        ledger.post(s, "TRADE", entries, ref_type="fill", ref_id=str(f.id), run_id=self.es["run_id"],
                    replay_ts_ms=self.hist_ts())
        o.filled_qty += q
        o.notional_filled += notional
        o.fee += fee
        self.acc["spread"] += spread
        self.acc["fees"] += fee
        user = s.get(User, uid)
        f.fields_json = {
            "alias": f"U-{uid}", "order_type": o.type, "order_qty": str(o.qty), "tolerance_bp": str(o.tolerance_bp),
            "market": rec.market, "mid": str(mid), "model_version": rec.model_info.get("version"),
            "model_mode": rec.mode, "model_latency_ms": rec.model_info.get("latency_ms"),
            "fallback_reason": rec.model_info.get("fallback_reason"), "raw": rec.raw, "signals": rec.signals,
            "adjustments": rec.adjustments,
            "posted": {"bids": [[str(p), str(z)] for p, z in rec.posted_bids],
                       "asks": [[str(p), str(z)] for p, z in rec.posted_asks]},
            "taken": {"side": "ask" if side == "BUY" else "bid", "level": level_no, "qty": str(q)},
            "inv_before": str(Z0), "inv_after": str(inv.qty), "cash_before": str(K0), "cash_after": str(hs.cash),
            "avg_cost_before": str(inv.value / inv.qty) if inv.qty else None,
            "spread_earned": str(spread), "fee": str(fee), "quote_mode": rec.mode,
            "inv_limit": str(self.L("max_inventory", sym)), "news_on": self.es["news_on"],
            "news": rec.model_info.get("news"),
            "run_id": self.es["run_id"], "session_no": self.es["session_no"], "user_email_hidden": True,
        }
        for hz in MARKOUT_H:
            s.add(TradeMarkout(fill_id=f.id, horizon_s=hz, final=False))
            self.pending_markouts.append({"fill_id": f.id, "sym": sym, "h": hz, "due": self.es["idx"] + hz * 2,
                                          "run": self.es["run_id"], "session": self.es["session_no"],
                                          "price": price, "qty": q, "side": side})
        self.out.append(("user", uid, "fill", self.fill_public(f)))
        self._event(s, "FILL", {"fill": f.id, "order": o.id, "sym": sym, "qty": str(q), "px": str(price)})
        return f

    def fill_public(self, f: Fill) -> dict:
        inst = INSTRUMENTS[f.symbol]
        return {"fill_id": f.id, "order_id": f.order_id, "symbol": f.symbol, "side": f.side,
                "qty": fs(f.qty, inst.qty_dp), "price": fs(f.price, inst.price_dp), "fee": fs(f.fee, 2 if not f.fee else 8),
                "t_ms": f.display_ts_ms, "created_ms": f.created_ms}

    def _persist_quote(self, s: Session, rec: QuoteRec) -> None:
        if rec.qid is not None:
            return
        q = Quote(symbol=rec.symbol, version=rec.version, run_id=rec.run_id, hist_ts_ms=rec.hist_ts, mid_ref=rec.mid,
                  source=rec.mode, model_version=rec.model_info.get("version"),
                  data_json={"raw": rec.raw, "adjustments": rec.adjustments, "signals": rec.signals,
                             "model": rec.model_info, "market": rec.market,
                             "bids": [[str(p), str(z)] for p, z in rec.posted_bids],
                             "asks": [[str(p), str(z)] for p, z in rec.posted_asks]})
        s.add(q)
        s.flush()
        rec.qid = q.id

    def _match_resting(self, s: Session) -> None:
        if not self.feed_ok() or self.es["kill_switch"] or self.es["risk_halt"]:
            return
        orders = s.execute(select(Order).where(Order.status.in_(ACTIVE), Order.type == "LIMIT")
                           .order_by(Order.engine_seq)).scalars().all()
        for o in orders:
            rec = self.sym[o.symbol].live
            if rec is None or rec.halted:
                continue
            best = rec.best_ask() if o.side == "BUY" else rec.best_bid()
            if best is None:
                continue
            if (o.side == "BUY" and best > o.limit_price) or (o.side == "SELL" and best < o.limit_price):
                continue
            before = o.filled_qty
            cf = (o.limit_price, None) if o.side == "BUY" else (None, o.limit_price)
            self._execute(s, o, rec, cf, resting=True)
            if o.filled_qty > before:
                self._o_event(s, o, "filled" if o.status == "filled" else "partly_filled",
                              f"filled {fs(o.filled_qty - before)} at the AI quote")
                self.out.append(("user", o.user_id, "order_update", self._order_dict(s, o)))
                self._queue_funds(s, o.user_id)

    def cmd_cancel_order(self, s: Session, uid: int, oid: str) -> dict:
        o = s.get(Order, oid)
        if o is None or o.user_id != uid:
            raise ApiError("NOT_FOUND", "Order not found")
        if o.type != "LIMIT" or o.status not in ACTIVE:
            raise ApiError("ORDER_NOT_CANCELLABLE", f"Order is {o.status}")
        self._close_order(s, o, "cancelled" if o.filled_qty == 0 else "cancelled", "USER_CANCELLED",
                          "Cancelled by you")
        self._event(s, "CANCEL", {"order": oid})
        return self._order_dict(s, o)

    # ------------------------------------------------------------------ users / funds
    def cmd_create_user(self, s: Session, email: str, display_name: str, pw_hash: str, role: str = "trader",
                        funds: Decimal | None = None) -> User:
        u = User(email=email, display_name=display_name, password_hash=pw_hash, role=role, status="active",
                 created_at_ms=now_ms())
        s.add(u)
        s.flush()
        if role == "trader":
            amt = funds if funds is not None else d(settings.starting_funds)
            s.add(Account(user_id=u.id, cash=ZERO, reserved=ZERO, starting_funds=amt))
            s.flush()
            ledger.post(s, "FUNDING", [(f"USER:{u.id}:CASH", amt, ZERO), ("SYSTEM:USER_FUNDING", ZERO, amt)],
                        ref_type="user", ref_id=str(u.id), run_id=self.es["run_id"], replay_ts_ms=self.hist_ts())
            a = s.get(Account, u.id)
            a.cash = amt
            for i, sym in enumerate(SYMBOLS):
                s.add(Watchlist(user_id=u.id, symbol=sym, position=i))
        return u

    def cmd_funds_reset(self, s: Session, uid: int, actor: str, enforce_limit: bool = True) -> dict:
        u = s.get(User, uid)
        wall = now_ms()
        recent = [t for t in (u.resets_json or []) if wall - t < 86_400_000]
        if enforce_limit and len(recent) >= 3:
            raise ApiError("RATE_LIMITED", "Funds reset limit reached (3 per day)", headers={"Retry-After": "3600"})
        for o in s.execute(select(Order).where(Order.user_id == uid, Order.type == "LIMIT", Order.status.in_(ACTIVE))).scalars():
            self._close_order(s, o, "cancelled", "FUNDS_RESET", "Cancelled by funds reset")
        a = s.get(Account, uid)
        entries: list[tuple[str, Decimal, Decimal]] = []
        for h in s.execute(select(Holding).where(Holding.user_id == uid)).scalars():
            if h.qty > 0 or h.cost != 0:
                entries += [(f"USER:{uid}:HOLDINGS:{h.symbol}", ZERO, h.qty), (f"MARKET:UNITS:{h.symbol}", h.qty, ZERO)]
            h.qty = ZERO
            h.reserved_qty = ZERO
        cost = sum((h.cost for h in s.execute(select(Holding).where(Holding.user_id == uid)).scalars()), ZERO)
        if cost != 0:
            entries += [("SYSTEM:USER_FUNDING", cost, ZERO), (f"USER:{uid}:HOLDINGS_COST", ZERO, cost)]
        for h in s.execute(select(Holding).where(Holding.user_id == uid)).scalars():
            h.cost = ZERO
        old = a.cash
        # reverse old cash, then re-fund
        if old != 0:
            entries += [("SYSTEM:USER_FUNDING", old, ZERO), (f"USER:{uid}:CASH", ZERO, old)]
        new = a.starting_funds
        entries += [(f"USER:{uid}:CASH", new, ZERO), ("SYSTEM:USER_FUNDING", ZERO, new)]
        ledger.post(s, "RESET", entries, ref_type="user", ref_id=str(uid), run_id=self.es["run_id"],
                    replay_ts_ms=self.hist_ts())
        a.cash, a.reserved = new, ZERO
        u.resets_json = recent + [wall]
        self._audit(s, actor, "funds_reset", f"user:{uid}", {"cash": str(old)}, {"cash": str(new)})
        fd = self.funds_dict(s, uid)
        self._queue_funds(s, uid)
        return fd

    # ------------------------------------------------------------------ admin commands
    def cmd_capital(self, s: Session, admin: str, amount: Decimal, typ: str, reason: str) -> dict:
        hs = s.get(HouseState, 1)
        if amount <= 0:
            raise ApiError("VALIDATION_ERROR", "amount must be positive")
        if typ == "withdraw" and hs.cash - amount < self.L("min_cash"):
            raise ApiError("VALIDATION_ERROR", "withdrawal would take house cash below the minimum cash level")
        sign = 1 if typ == "deposit" else -1
        amt = q8(amount)
        if amt <= 0:
            raise ApiError("VALIDATION_ERROR", "amount must be at least 0.00000001")
        if typ == "deposit":
            ents = [("HOUSE:CASH", amt, ZERO), ("HOUSE:CAPITAL", ZERO, amt)]
        else:
            ents = [("HOUSE:CAPITAL", amt, ZERO), ("HOUSE:CASH", ZERO, amt)]
        jid = ledger.post(s, "DEPOSIT" if typ == "deposit" else "WITHDRAW", ents, ref_type="capital", ref_id=typ,
                          run_id=self.es["run_id"], replay_ts_ms=self.hist_ts())
        hs.cash += sign * amt
        self.acc["deposits"] += sign * amt
        ev = CapitalEvent(t_ms=now_ms(), type=typ, amount=amt, admin=admin, reason=reason, journal_id=jid)
        s.add(ev)
        self._audit(s, admin, f"capital_{typ}", "house", None, {"amount": str(amt)}, reason)
        self._event(s, "CAPITAL", {"type": typ, "amount": str(amt)})
        s.flush()
        return {"id": ev.id, "cash": fs(hs.cash, 2)}

    def cmd_restock(self, s: Session, admin: str, sym: str, qty: Decimal, destock: bool) -> dict:
        if not self.feed_ok() or self.es["kill_switch"]:
            raise ApiError("MARKET_UNAVAILABLE", "Restocking unavailable")
        row = self._rowd(sym, self.store.row(self.sess, sym, self.es["idx"])) if self.store.row(self.sess, sym, self.es["idx"]) else None
        if row is None:
            raise ApiError("MARKET_UNAVAILABLE", "No market data for this instrument")
        if destock:
            r = self._do_destock(s, sym, qty, row)
        else:
            r = self._do_restock(s, sym, qty, "restock", row)
        if r is None:
            raise ApiError("VALIDATION_ERROR", "Not possible: check quantity, inventory limits and house cash")
        self._audit(s, admin, "destock" if destock else "restock", sym, None, {"qty": str(r["qty"])})
        self._refresh_house_cache(s)
        return {k: (str(v) if isinstance(v, Decimal) else v) for k, v in r.items()}

    def cmd_kill(self, s: Session, admin: str, reason: str) -> dict:
        self.es["kill_switch"] = True
        self._audit(s, admin, "kill_switch", "engine", None, {"on": True}, reason)
        self._alert(s, "critical", "kill_switch", f"Kill switch engaged by {admin}: {reason}", dedupe_s=0)
        self._event(s, "KILL", {"by": admin, "reason": reason})
        self._rebuild_now(s)
        return {"kill_switch": True}

    def cmd_resume(self, s: Session, admin: str) -> dict:
        if self.es["risk_halt"] and "daily loss" in (self.es["risk_halt"] or ""):
            self._check_daily_loss_value(s)
            if self._daily_pnl < -self.L("max_daily_loss"):
                raise ApiError("VALIDATION_ERROR", "Daily loss limit still breached: raise max_daily_loss (audited) or wait for the next session")
        self.es["kill_switch"] = False
        self.es["risk_halt"] = None
        self._audit(s, admin, "resume", "engine", None, {"on": False})
        self._event(s, "RESUME", {"by": admin})
        self._rebuild_now(s)
        return {"kill_switch": False}

    def _check_daily_loss_value(self, s: Session) -> None:
        eq = self._equity(s)
        deps = d(self.session_open.get("deposits", "0"))
        self._daily_pnl = eq - d(self.session_open["equity"]) - (self.acc["deposits"] - deps)

    def daily_pnl(self, s: Session) -> Decimal:
        self._check_daily_loss_value(s)
        return self._daily_pnl

    def _rebuild_now(self, s: Session) -> None:
        self._step_quotes(s, {})
        self.out.append(("market", "status", {"status": self.market_status()}))

    def cmd_set_limits(self, s: Session, admin: str, patch: dict, reason: str) -> dict:
        before = json.loads(json.dumps(self.limits))
        new = json.loads(json.dumps(self.limits))
        for k, v in patch.items():
            if k not in new:
                raise ApiError("VALIDATION_ERROR", f"unknown limit '{k}'")
            if isinstance(new[k], dict):
                if not isinstance(v, dict):
                    raise ApiError("VALIDATION_ERROR", f"limit '{k}' needs a per-symbol object")
                for sk, sv in v.items():
                    if sk not in INSTRUMENTS:
                        raise ApiError("VALIDATION_ERROR", f"unknown symbol {sk}")
                    new[k][sk] = str(self._num(sv, k))
            elif isinstance(new[k], bool):
                if not isinstance(v, bool):
                    raise ApiError("VALIDATION_ERROR", f"limit '{k}' must be true or false")
                new[k] = v
            elif isinstance(new[k], int):
                new[k] = int(self._num(v, k))
            else:
                new[k] = str(self._num(v, k))
        if Decimal(new["max_tolerance_bp"]) > 100 or Decimal(new["max_distance_bp"]) <= 0:
            raise ApiError("VALIDATION_ERROR", "max_tolerance_bp<=100 and max_distance_bp>0 required")
        if not (10 <= int(new["model_timeout_ms"]) <= 1000):
            raise ApiError("VALIDATION_ERROR", "model_timeout_ms must be within 10..1000 (the engine waits for it each step)")
        if Decimal(new["user_fee_bp"]) < 0 or Decimal(new["user_fee_bp"]) > 10:
            raise ApiError("VALIDATION_ERROR", "user_fee_bp must be within 0..10")
        self.limits = new
        self._audit(s, admin, "limits_change", "risk", before, new, reason)
        self._rebuild_now(s)
        return new

    @staticmethod
    def _num(v, k):
        try:
            x = Decimal(str(v))
            if not x.is_finite() or x < 0:
                raise ValueError
            return x
        except Exception:  # noqa: BLE001
            raise ApiError("VALIDATION_ERROR", f"limit '{k}' must be a non-negative number")

    def cmd_replay(self, s: Session, admin: str, action: str, speed: int | None, reset_users: bool = False) -> dict:
        if self.store.streaming:
            raise ApiError("VALIDATION_ERROR", "Replay controls unavailable on a live stream")
        """restart = a NEW RUN (run_id+1, new seeded day order, open orders cancelled, cost bases rebased with the seam
        excluded from P&L). Balances are KEPT by default (user cash/holdings, house cash/inventory/P&L continue);
        reset_users=true additionally re-funds every trader to their starting funds in the same transaction."""
        st = self.es
        if action == "play":
            st["status"] = "running"
        elif action == "pause":
            st["status"] = "paused"
        elif action == "speed":
            if speed is None or not (1 <= speed <= 20):
                raise ApiError("VALIDATION_ERROR", "speed must be 1..20")
            st["speed"] = int(speed)
        elif action == "restart":
            self._switch_session(s, 0, "admin restart", restart=True)
            if reset_users:
                for uid in s.execute(select(User.id).where(User.role == "trader")).scalars().all():
                    self.cmd_funds_reset(s, uid, admin, enforce_limit=False)
            st["status"] = "running"
            self._step_quotes(s, {})
        else:
            raise ApiError("VALIDATION_ERROR", "unknown action")
        self._audit(s, admin, f"replay_{action}", "replay", None,
                    {"speed": st["speed"], "status": st["status"], "run_id": st["run_id"],
                     **({"reset_users": reset_users, "balances": "re-funded" if reset_users else "kept"} if action == "restart" else {})})
        self.out.append(("market", "clock", self.clock_dict()))
        self._save_state(s)
        return self.clock_dict()

    def cmd_quoter(self, s: Session, admin: str, mode: str) -> dict:
        if mode == "model" and not self.holder.loaded:
            raise ApiError("VALIDATION_ERROR", "No model is loaded; activate one under /admin/models first")
        before = self.es["quoter_mode"]
        self.es["quoter_mode"] = mode
        self._audit(s, admin, "quoter_mode", "engine", {"mode": before}, {"mode": mode})
        self._rebuild_now(s)
        return {"quoter_mode": mode}

    def cmd_news_toggle(self, s: Session, admin: str, on: bool) -> dict:
        if not self.news_cfg()["enabled"]:
            raise ApiError("VALIDATION_ERROR", "The active model does not use a news input (its model card has news disabled), "
                                               "so the news switch has no effect. Activate a news-enabled model first.")
        self.es["news_on"] = on
        self._audit(s, admin, "news_toggle", "engine", None, {"on": on})
        return {"news_on": on}

    def cmd_activate_model(self, s: Session, admin: str, model_id: str, prepared=None) -> dict:
        if prepared is not None:
            self.holder = prepared
        if model_id == "rule":
            if prepared is None:
                self.holder.unload()
            self.es["active_model"] = None
            self.es["quoter_mode"] = "rule"
        else:
            if self.holder.model_id != model_id or not self.holder.loaded:   # normally preloaded by the API in a thread
                ok, msg = self.holder.load(model_id)
                if not ok:
                    raise ApiError("VALIDATION_ERROR", msg)
            self.es["active_model"] = model_id
        self._audit(s, admin, "activate_model", model_id)
        self._rebuild_now(s)
        return {"active": self.es["active_model"]}

    def cmd_flag(self, s: Session, admin: str, fill_id: int, note: str) -> dict:
        f = s.get(Fill, fill_id)
        if f is None:
            raise ApiError("NOT_FOUND", "Fill not found")
        f.flagged, f.flag_note = True, note
        self._audit(s, admin, "flag_fill", f"fill:{fill_id}", None, {"note": note})
        return {"fill_id": fill_id, "flagged": True}

    def cmd_ack_alert(self, s: Session, admin: str, aid: int) -> dict:
        a = s.get(Alert, aid)
        if a is None:
            raise ApiError("NOT_FOUND", "Alert not found")
        a.ack_by, a.ack_ms = admin, now_ms()
        self._audit(s, admin, "ack_alert", f"alert:{aid}")
        return {"id": aid, "acked": True}

    # ------------------------------------------------------------------ command plumbing
    def submit(self, fn, *args, **kw):
        """Queue a sync command (fn(session, ...)) for the engine task; returns an awaitable future."""
        fut = asyncio.get_running_loop().create_future()
        self.cmds.append((fn, args, kw, fut))
        self.wake.set()
        return fut

    async def call(self, fn, *args, **kw):
        if len(self.cmds) > 500:
            raise ApiError("ENGINE_BUSY", "Engine is busy, please retry", 503)
        return await self.submit(fn, *args, **kw)

    def run_cmd(self, fn, *args, **kw):
        """Execute one command in a single transaction (also usable synchronously from scripts)."""
        previous = self.store, self.await_open, self.feed_id, self.holder
        snap = {}
        for sym in SYMBOLS:
            ss = self.sym[sym]
            live = ss.live
            snap[sym] = {"v": ss.version, "live": live, "ring": list(ss.ring.items()),
                         "rem": [lv.remaining for lv in (live.bids + live.asks)] if live else [],
                         "qid": live.qid if live else None, "sup": live.superseded_wall if live else None,
                         "lm": ss.last_restock_idx}
        acc_snap = {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.acc.items()}
        es_snap = dict(self.es)
        lim_snap = json.loads(json.dumps(self.limits))
        so_snap = dict(self.session_open)
        pend = list(self.pending_markouts)
        self.out = []
        s = SessionLocal()
        try:
            res = fn(s, *args, **kw)
            if self.es.get("seq") is not None and fn.__name__ != "_ledger_check":
                self._save_state(s)
            s.commit()
            if self.holder is not previous[3]:
                previous[3].pool.shutdown(wait=False, cancel_futures=True)
        except BaseException:
            s.rollback()
            ledger.clear_cache()
            self.store, self.await_open, self.feed_id, self.holder = previous
            self.acc, self.es, self.limits, self.session_open = acc_snap, es_snap, lim_snap, so_snap
            self.pending_markouts = pend
            for sym in SYMBOLS:      # undo in-memory quote state (the DB transaction is gone)
                ss, sn = self.sym[sym], snap[sym]
                ss.version, ss.live, ss.last_restock_idx = sn["v"], sn["live"], sn["lm"]
                ss.ring = OrderedDict(sn["ring"])
                if sn["live"] is not None:
                    for lv, r in zip(sn["live"].bids + sn["live"].asks, sn["rem"]):
                        lv.remaining = r
                    sn["live"].qid, sn["live"].superseded_wall = sn["qid"], sn["sup"]
            self.out = []
            try:
                with SessionLocal() as s2:
                    self._refresh_house_cache(s2)      # caches may hold uncommitted values from the failed command
            except Exception:  # noqa: BLE001
                log.exception("cache refresh after rollback failed")
            raise
        finally:
            s.close()
        out, self.out = self.out, []
        self._flush(out)
        return res

    def _flush(self, out: list[tuple]) -> None:
        if self.hub is None:
            return
        try:
            self.hub.dispatch(self, out)
        except Exception:  # noqa: BLE001
            log.exception("hub dispatch failed")

    async def _exec(self, item) -> None:
        fn, args, kw, fut = item
        try:
            res = self.run_cmd(fn, *args, **kw)
            if not fut.done():
                fut.set_result(res)
        except ApiError as e:
            if not fut.done():
                fut.set_exception(e)
        except Exception as e:  # noqa: BLE001
            log.exception("command failed")
            if not fut.done():
                fut.set_exception(e)

    def _open_feed(self, s):
        self.es["idx"] = 0
        self.await_open = False
        self._rebase(s)
        self._rebuild_now(s)
        self.out.append(("market", "resync", {}))

    async def advance(self):
        if self.store.streaming and self.store.synced and not self.feed_ok():
            self.store.invalidate("observation expired")
        if self.store.prepare(self):
            if self.await_open:
                self.run_cmd(self._open_feed)
                return
            results = await self._gather_model()
            if self.feed_ok():
                self.run_cmd(self.step_sync, results)
                return
        if not self.feed_ok() and any(ss.live and not ss.live.halted for ss in self.sym.values()):
            self.run_cmd(self._rebuild_now)

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        next_step = next_health = loop.time()
        last_status = None
        while not self._stop:
            now = loop.time()
            running = self.es["status"] == "running"
            timeout = max(0.0, next_step - now) if running else 0.2
            if not self.cmds:
                try:
                    self.wake.clear()
                    await asyncio.wait_for(self.wake.wait(), timeout)
                except asyncio.TimeoutError:
                    pass
            while self.cmds:
                await self._exec(self.cmds.popleft())
            now = loop.time()
            if self.es["status"] == "running" and now >= next_step:
                try:
                    await self.advance()
                except Exception:  # noqa: BLE001
                    log.exception("step failed")
                    if self.store.streaming:
                        self.store.invalidate("step failure")
                next_step += .05 if self.store.streaming else STEP_S / max(1, self.es["speed"])
                if next_step < loop.time() - 1.0:
                    next_step = loop.time()
            elif self.es["status"] != "running":
                next_step = loop.time()
            status = self.store.health()["status"], self.feed_ok()
            if status != last_status or now >= next_health:
                try:
                    self.run_cmd(telemetry.health, self)
                    last_status = status
                except Exception:
                    log.exception("health persistence failed")
                next_health = now + 5
            if time.monotonic() - self.last_ledger_check > 60:
                self.last_ledger_check = time.monotonic()
                try:
                    self.run_cmd(self._ledger_check)
                except Exception:  # noqa: BLE001
                    log.exception("ledger check failed")

    def _ledger_check(self, s: Session) -> None:
        r = ledger.reconcile(s)
        self.ledger_status = {"ok": r["ok"], "problems": r["problems"]}
        if not r["ok"]:
            self.es["kill_switch"] = True
            self._alert(s, "critical", "ledger_mismatch", "Ledger/cache mismatch: " + "; ".join(r["problems"][:3]),
                        dedupe_s=60)
            self._rebuild_now(s)
        self._save_state(s)

    def start(self) -> None:
        self.run_cmd(telemetry.begin, self)
        self.store.start()
        self.wake = asyncio.Event()
        self.task = asyncio.get_running_loop().create_task(self.run())

    async def stop(self) -> None:
        self._stop = True
        await self.store.stop()
        if self.wake:
            self.wake.set()
        if self.task:
            try:
                await asyncio.wait_for(self.task, 3)
            except Exception:  # noqa: BLE001
                self.task.cancel()
        if self.feed_id:
            self.run_cmd(telemetry.close, self)
        self.holder.pool.shutdown(wait=False, cancel_futures=True)


def _has_loop() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False

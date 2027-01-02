"""Public, read-only Bybit V5 linear stream. No authenticated operations."""
import asyncio
import json
import logging
import math
import time
import ssl
import certifi
from collections import deque
from contextlib import suppress

import pandas as pd
import websockets

from ..config import feed
from ..db import now_ms
from ..instruments import INSTRUMENTS
from .store import MarketDataProvider, Session, _build_sym
from ai_models.quoteo_train import _bands, _ofi_side, finalize_replay_frame

URL = "wss://stream.bybit.com/v5/public/linear"
BOOK = f"orderbook.{feed.depth}.{feed.symbol}"
TRADES = f"publicTrade.{feed.symbol}"
log = logging.getLogger("dealer.feed")


class SequenceGap(ValueError):
    pass


def number(raw, zero=False):
    x = float(raw)
    if not math.isfinite(x) or x < 0 or (not zero and x == 0):
        raise ValueError("invalid price or size")
    return x


class OrderBook:
    def __init__(self, symbol=feed.symbol):
        self.symbol = symbol
        self.u = self.seq = self.ts = 0
        self.sides = [{}, {}]

    def apply(self, msg):
        data = msg["data"]
        snap = msg["type"] == "snapshot"
        u, seq, ts = data["u"], data["seq"], msg["ts"]
        if (data["s"] != self.symbol or msg["type"] not in ("snapshot", "delta")
                or any(type(x) is not int or x <= 0 for x in (u, seq, ts))):
            raise ValueError("invalid book header")
        # seq compares across depths and can jump. u continuity is a conservative policy.
        if not snap and (not self.u or u != self.u + 1 or seq <= self.seq or ts < self.ts or u == 1):
            raise SequenceGap("book continuity lost")
        sides = []
        one = five = 0.
        for bid, key, old in zip((True, False), ("b", "a"), self.sides):
            levels = {} if snap else old.copy()
            for price, qty in data[key]:
                p, q = number(price), number(qty, zero=True)
                if q:
                    levels[p] = q
                else:
                    levels.pop(p, None)
            top = sorted(levels.items(), reverse=bid)[:feed.depth]
            if len(top) < 5:
                raise ValueError("incomplete depth")
            if not snap:
                a, b = _ofi_side(list(old.items())[:5], top, 5, bid)
                one += a
                five += b
            sides.append(dict(top))
        if next(iter(sides[0])) >= next(iter(sides[1])):
            raise ValueError("locked or crossed book")
        self.sides = sides
        self.u, self.seq, self.ts = u, seq, ts
        return one, five

    def fields(self):
        mid = sum(next(iter(side)) for side in self.sides) / 2
        out = {}
        for key, side in zip(("bid", "ask"), self.sides):
            levels = list(side.items())[:500]
            if len(levels) < 500 and abs(levels[-1][0] - mid) <= mid * .0005:
                raise ValueError("depth band truncated")
            for i, (p, q) in enumerate(levels[:5]):
                suffix = str(i+1) if i else ""
                out[key+"_px"+suffix], out[key+"_qty"+suffix] = p, q
            bands = _bands(dict(levels), mid, key == "bid")
            for name, depth in zip(("05bp", "1bp", "2bp", "5bp"), bands):
                out[key+"_dep_"+name] = depth
        return out


class Aggregator:
    """Delay publication until a book event passes the end by 200 ms for cross-topic skew."""
    def __init__(self, symbol=feed.symbol):
        self.symbol = symbol
        self.book_topic = f"orderbook.{feed.depth}.{symbol}"
        self.trade_topic = f"publicTrade.{symbol}"
        self.book = OrderBook(symbol)
        self.end = self.closed = self.start = self.count = 0
        self.one = self.five = 0.
        self.pending = deque()
        self.trades = {}
        self.last = None

    def push(self, msg):
        ts = msg["ts"]
        if msg["topic"] == self.trade_topic:
            if msg["type"] != "snapshot":
                raise ValueError("invalid trade type")
            for item in msg["data"]:
                t = item["T"]
                if (item["s"] != self.symbol or item["S"] not in ("Buy", "Sell")
                        or type(t) is not int or t <= 0 or abs(t-ts) > feed.stale):
                    raise ValueError("invalid trade")
                if not self.start or t <= self.start:
                    continue
                if t <= self.closed:
                    raise ValueError("late trade after publication")
                self.trades[item["i"]] = (t, number(item["p"]), number(item["v"]), item["S"].lower())
            return []
        if msg["topic"] != self.book_topic:
            raise ValueError("unexpected topic")
        if msg["type"] == "snapshot":
            self.__init__(self.symbol)
            self.start = self.closed = ((ts+499)//500)*500
            self.end = self.start + 500
        elif not self.end or ts - self.book.ts > feed.stale:
            raise SequenceGap("missing snapshot or stale book")
        while ts > self.end:
            if not self.count:
                raise ValueError("empty book interval")
            self.pending.append(dict(self.book.fields(), ts_ms=self.end, ofi_l1=self.one,
                                     ofi_l5=self.five, n_quote_updates=self.count,
                                     stale_ms=0, gap_flag=False))
            self.one = self.five = 0.
            self.count = 0
            self.end += 500
        one, five = self.book.apply(msg)
        if ts > self.start:
            self.one += one
            self.five += five
            self.count += 1
        ready = []
        while self.pending and self.pending[0]["ts_ms"] + 200 <= ts:
            row = self.pending.popleft()
            self.closed = row["ts_ms"]
            ids = [k for k, v in self.trades.items() if v[0] <= self.closed]
            trades = sorted((self.trades.pop(k) for k in ids), key=lambda v: v[0])
            prices = [p for _, p, _, _ in trades]
            vol = sum(v[2] for v in trades)
            if prices:
                self.last = prices[-1]
            row.update(trade_n=len(trades), trade_vol=vol, last_px=self.last,
                       trade_buy_vol=sum(v[2] for v in trades if v[3] == "buy"),
                       trade_sell_vol=sum(v[2] for v in trades if v[3] == "sell"),
                       trade_min_px=min(prices, default=None), trade_max_px=max(prices, default=None),
                       vwap=sum(v[1]*v[2] for v in trades)/vol if vol else None)
            ready.append((row, trades))
        return ready


class BybitLiveMarketDataProvider(MarketDataProvider):
    streaming = True
    synthetic = False
    source_label = "LIVE DATA – SIMULATED TRADING"
    venue = "bybit"
    preroll = 0
    task = None

    def __init__(self, symbols=("BTC",)):
        self.symbols = tuple(symbols)
        self.venues = {sym: INSTRUMENTS[sym].venue_symbol for sym in self.symbols}
        self.label = "Bybit " + ", ".join(self.venues.values())
        self.sessions = [Session(0, self.label, 0, 1)]
        self.received = self.exchange = self.gaps = self.reconnects = self.published = 0
        self.ready = deque()
        self.histories = {sym: deque(maxlen=1800) for sym in self.symbols}
        self.history = self.histories[self.symbols[0]]
        self.invalidate("connecting")

    def invalidate(self, reason):
        self.status = reason
        self.ready.clear()
        for history in self.histories.values():
            history.clear()
        self.synced = False
        self.published = 0

    def age(self):
        return max(0, now_ms() - min(self.exchange, self.received, self.published)) if self.published else 10**9

    def health(self):
        ok = self.synced and self.age() <= feed.stale
        return dict(mode="live", healthy=ok, status=self.status if not self.synced or ok else "stale",
                    synchronised=self.synced and ok, gaps=self.gaps, reconnects=self.reconnects,
                    exchange_ms=self.exchange, received_ms=self.received, age_ms=self.age())

    def data_age_ms(self, sess, sym, i):
        return self.age()

    def row(self, sess, sym, i):
        return super().row(sess, sym, i) if self.health()["healthy"] else None

    def prepare(self, engine):
        if not self.ready:
            return False
        batch = self.ready.popleft()
        if len(self.symbols) == 1:
            batch = {self.symbols[0]: batch}
        timestamp = batch[self.symbols[0]][0]["ts_ms"]
        if now_ms() - timestamp > min(feed.stale, int(engine.limits["stale_data_ms"])):
            self.invalidate("observation expired")
            return False
        data = {}
        for sym, history in self.histories.items():
            history.append(batch[sym])
            frame = finalize_replay_frame(pd.DataFrame([r for r, _ in history]))
            book = frame.rename(columns={"bid_px": "bid", "ask_px": "ask"})
            prints = pd.DataFrame([(t+499, p, q, side) for _, trades in history for t,p,q,side in trades],
                                  columns=["ts_ms", "price", "qty", "side"])
            t0, n = int(book.ts_ms.iloc[0]), len(book)
            data[sym] = _build_sym(book, prints, t0, n)
        self.sessions[0] = Session(0, self.label, t0, n, data)
        shift = engine.es["idx"] + 2 - n
        if n == 1:
            for m in engine.pending_markouts:
                m["due"] = -1
            for ss in engine.sym.values():
                ss.last_restock_idx = -10**9
        elif shift:
            for m in engine.pending_markouts:
                m["due"] -= shift
            for ss in engine.sym.values():
                ss.last_restock_idx -= shift
        engine.es["idx"] = n - 2
        self.published = timestamp
        self.synced = True
        self.status = "connected"
        return True

    async def consume(self, ws):
        streams = {sym: Aggregator(venue) for sym, venue in self.venues.items()}
        topics = {topic: sym for sym, agg in streams.items() for topic in (agg.book_topic, agg.trade_topic)}
        pending = {sym: deque() for sym in streams}
        await ws.send(json.dumps({"op": "subscribe", "args": list(topics)}))
        self.status = "subscribing"
        ack = False
        ping = started = time.monotonic()
        last = dict.fromkeys(streams, started)
        while True:
            raw = await asyncio.wait_for(ws.recv(), feed.stale/1000)
            t = time.monotonic()
            if t-min(last.values()) > feed.stale/1000 or (self.synced and self.age() > feed.stale) or (not ack and t-started > feed.timeout):
                raise TimeoutError("stream stale")
            if t-ping >= 20:
                await ws.send('{"op":"ping"}')
                ping = t
            msg = json.loads(raw)
            if self.status in ("observation expired", "step failure"):
                raise TimeoutError("observation expired")
            if msg.get("op") == "subscribe":
                if msg.get("success") is not True:
                    raise ValueError("subscription rejected")
                ack = True
                # Keep pre-ack book updates but start all trade buckets after acknowledgement.
                boundary = ((max(now_ms(), *(a.book.ts for a in streams.values()))+499)//500)*500
                for agg in streams.values():
                    if agg.book.u:
                        agg.start = agg.closed = boundary
                        agg.end = boundary + 500
                continue
            if "topic" not in msg:
                continue
            sym = topics[msg["topic"]]
            agg = streams[sym]
            now = now_ms()
            if not ack:
                if msg["topic"] == agg.book_topic:
                    agg.book.apply(msg)
                    last[sym] = t
                continue
            if not -250 <= now-msg["ts"] <= feed.stale:
                raise ValueError("exchange clock outside freshness limit")
            if msg["topic"] == agg.book_topic:
                if msg["type"] == "snapshot":
                    self.invalidate("synchronising")
                    for queue in pending.values():
                        queue.clear()
                last[sym] = t
                self.exchange = min(msg["ts"] if k == sym else a.book.ts for k,a in streams.items())
                self.received = now
            pending[sym].extend(agg.push(msg))
            # One writer clock. Drop unmatched startup buckets, never combine different times.
            while all(pending.values()):
                newest = max(q[0][0]["ts_ms"] for q in pending.values())
                if any(q[0][0]["ts_ms"] < newest for q in pending.values()):
                    for q in pending.values():
                        if q[0][0]["ts_ms"] < newest:
                            q.popleft()
                    continue
                batch = {k: q.popleft() for k,q in pending.items()}
                self.ready.append(batch[sym] if len(batch) == 1 else batch)
            if len(self.ready) > 3 or max(map(len, pending.values())) > 5:
                raise ValueError("consumer behind")

    async def run(self):
        while True:
            try:
                context = ssl.create_default_context()
                context.load_verify_locations(certifi.where())
                async with websockets.connect(URL, ssl=context, open_timeout=feed.timeout, close_timeout=1) as ws:
                    try:
                        await self.consume(ws)
                    finally:
                        self.invalidate("disconnected")
            except Exception as exc:
                self.gaps += int(isinstance(exc, SequenceGap))
                self.invalidate(type(exc).__name__)
                log.warning("Bybit feed unavailable: %s", type(exc).__name__)
            await asyncio.sleep(feed.retry)
            self.reconnects += 1

    def start(self):
        self.task = asyncio.create_task(self.run())

    async def stop(self):
        if self.task:
            self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task
        self.invalidate("stopped")

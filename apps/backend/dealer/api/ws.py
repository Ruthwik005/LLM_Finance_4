from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import select

from ..config import settings
from ..db import SessionLocal, now_ms
from ..errors import ApiError
from ..instruments import INSTRUMENTS, SYMBOLS
from ..money import fs
from . import serializers as ser
from .deps import COOKIE, lookup_session

log = logging.getLogger("dealer.ws")
router = APIRouter()


class Conn:
    def __init__(self, ws: WebSocket, channel: str, user_id: int, symbols: list[str]):
        self.ws, self.channel, self.user_id, self.symbols = ws, channel, user_id, symbols
        self.q: asyncio.Queue = asyncio.Queue(100)
        self.seq = 0
        self.last_tick: dict[str, tuple] = {}
        self.news_seen: dict[str, str] = {}

    def put(self, type_: str, data) -> None:
        if self.q.full():
            while not self.q.empty():
                try:
                    self.q.get_nowait()
                except asyncio.QueueEmpty:
                    break
            self.q.put_nowait({"type": "resync", "data": {}})
            return
        self.q.put_nowait({"type": type_, "data": data})


class Hub:
    def __init__(self) -> None:
        self.conns: dict[str, set[Conn]] = defaultdict(set)
        self.engine = None
        self.task: asyncio.Task | None = None

    def count_user(self, uid: int) -> int:
        return sum(1 for cs in self.conns.values() for c in cs if c.user_id == uid)

    def dispatch(self, engine, out: list[tuple]) -> None:
        for item in out:
            kind = item[0]
            if kind == "user":
                _, uid, typ, data = item
                for c in self.conns["user"]:
                    if c.user_id == uid:
                        c.put(typ, data)
            elif kind == "market":
                _, typ, data = item
                for c in self.conns["market"]:
                    c.put(typ, data)
            elif kind == "admin":
                _, typ, data = item
                for c in self.conns["admin"]:
                    c.put(typ, data)

    def start(self, engine) -> None:
        self.engine = engine
        self.task = asyncio.get_running_loop().create_task(self._ticker())

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()

    async def _ticker(self) -> None:
        eng = self.engine
        last_clock = last_admin = 0.0
        while True:
            try:
                await asyncio.sleep(0.25)
                if not eng.ready:
                    continue
                now = time.monotonic()
                markets = self.conns["market"]
                if markets:
                    snaps: dict[str, dict] = {}
                    for c in list(markets):
                        for sym in c.symbols:
                            rec = eng.sym[sym].live
                            sig = (eng.hist_ts(), eng.feed_ok(), rec.version if rec else 0, eng.store.ltp(eng.sess, sym, eng.es["idx"]),
                                   tuple(lv.remaining for lv in (rec.bids + rec.asks)) if rec else ())
                            if c.last_tick.get(sym) != sig:
                                c.last_tick[sym] = sig
                                if sym not in snaps:
                                    snaps[sym] = ser.market_snapshot(eng, sym)
                                c.put("tick", snaps[sym])
                    if now - last_clock >= 1.0:
                        last_clock = now
                        clk = eng.clock_dict()
                        for c in list(markets):
                            c.put("clock", clk)
                        st = eng.market_status()
                        for c in list(markets):
                            if getattr(c, "last_status", None) != st:
                                c.last_status = st
                                c.put("status", {"status": st})
                        for c in list(markets):
                            for sym in c.symbols:
                                items = [n for n in eng.store.news_items(eng.sess, sym, eng.es["session_no"])
                                         if n["idx"] <= eng.es["idx"]]
                                if items and c.news_seen.get(sym) != items[-1]["id"]:
                                    first = sym not in c.news_seen
                                    c.news_seen[sym] = items[-1]["id"]
                                    if not first:
                                        n = items[-1]
                                        c.put("news", {"symbol": sym, "id": n["id"], "headline": n["headline"],
                                                       "source": n["source"],
                                                       "published_ms": eng.store.hist_ts(eng.sess, n["idx"]),
                                                       "sentiment": {"label": n["label"], "score": f"{n['score']:.2f}"},
                                                       "illustrative": True})
                admins = self.conns["admin"]
                if admins and now - last_admin >= 1.0:
                    last_admin = now
                    with SessionLocal() as s:
                        from .admin import inv_items
                        inv = inv_items(eng, s)
                    for c in list(admins):
                        c.put("inventory", {"items": inv})
                        for sym, dec in eng.decision_log.items():
                            c.put("decision", {"symbol": sym, **json.loads(json.dumps(dec, default=str))})
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.exception("ws ticker")


hub = Hub()


def _origin_ok(ws: WebSocket) -> bool:
    o = ws.headers.get("origin")
    return o in settings.allowed_origins or (o is None and not settings.cookie_secure)


SINCE_MAX = 100          # max replayed items per type; beyond that the client gets {"type":"resync"} instead
SINCE_WINDOW_MS = 24 * 3_600_000


def _replay_since(eng, s, conn: Conn, uid: int, raw: str) -> None:
    """/api/ws/user?since=<wall ms>: re-send what the client missed (orders touched and fills made after `since`).
    `since` is the largest `updated_ms` / fill `created_ms` the client has seen (0 = everything recent). Too many missed
    items, an unparsable value or a window older than 24 h gives a single `resync` (client refetches snapshots)."""
    from ..models import Fill, Order
    try:
        since = int(raw)
    except ValueError:
        conn.put("resync", {})
        return
    if since < now_ms() - SINCE_WINDOW_MS:
        since = now_ms() - SINCE_WINDOW_MS
    orders = s.execute(select(Order).where(Order.user_id == uid, Order.updated_ms > since)
                       .order_by(Order.updated_ms).limit(SINCE_MAX + 1)).scalars().all()
    fills = s.execute(select(Fill).where(Fill.user_id == uid, Fill.created_ms > since)
                      .order_by(Fill.id).limit(SINCE_MAX + 1)).scalars().all()
    if len(orders) > SINCE_MAX or len(fills) > SINCE_MAX:
        conn.put("resync", {})
        return
    for f in fills:
        conn.put("fill", {**eng.fill_public(f), "replayed": True})
    for o in orders:
        conn.put("order_update", {**eng._order_dict(s, o), "replayed": True})


async def _serve(ws: WebSocket, channel: str) -> None:
    eng = ws.app.state.engine
    if not _origin_ok(ws):          # reject cross-site WebSocket hijacking before the handshake completes
        await ws.close(4403)
        return
    await ws.accept()
    try:
        with SessionLocal() as db:
            user, _row = lookup_session(db, ws.cookies.get(COOKIE))
    except ApiError as e:
        await ws.close(4401 if e.code == "UNAUTHENTICATED" else 4403)
        return
    if channel == "admin" and user.role != "admin":
        await ws.close(4403)
        return
    if sum(1 for c in hub.conns[channel] if c.user_id == user.id) >= 6:
        await ws.close(4429)
        return
    syms = SYMBOLS
    if channel == "market":
        raw = ws.query_params.get("symbols")
        if raw:
            syms = [s.strip().upper() for s in raw.split(",") if s.strip().upper() in INSTRUMENTS]
    conn = Conn(ws, channel, user.id, syms)
    hub.conns[channel].add(conn)
    if eng is None or not eng.ready:
        await ws.close(1013)
        hub.conns[channel].discard(conn)
        return

    async def sender():
        check_at = time.monotonic() + 15
        while True:
            if time.monotonic() >= check_at:
                try:
                    with SessionLocal() as db:
                        current, _ = lookup_session(db, ws.cookies.get(COOKIE), touch=False)
                        if channel == "admin" and current.role != "admin":
                            return
                except ApiError:
                    await ws.close(4401)
                    return
                check_at = time.monotonic() + 15
            try:
                msg = await asyncio.wait_for(conn.q.get(), 5.0)
            except asyncio.TimeoutError:
                msg = {"type": "hb", "data": {}}
            conn.seq += 1
            try:       # a client that stops reading must not pin a task forever (the bounded queue already caps memory)
                await asyncio.wait_for(ws.send_text(json.dumps({"channel": channel, "seq": conn.seq, "type": msg["type"],
                                                                "ts_ms": now_ms(), "data": msg["data"]}, default=str)), 10)
            except asyncio.TimeoutError:
                log.info("ws %s client too slow, closing", channel)
                return

    async def receiver():
        while True:
            await ws.receive_text()   # ignore client messages; detects disconnects

    # initial snapshots so a fresh client has data immediately
    if channel == "market":
        conn.put("clock", eng.clock_dict())
        conn.last_status = eng.market_status()
        conn.put("status", {"status": conn.last_status})
        for sym in syms:
            conn.put("tick", ser.market_snapshot(eng, sym))
    elif channel == "user":
        if user.role != "trader":
            await ws.close(4403)
            hub.conns[channel].discard(conn)
            return
        with SessionLocal() as s:
            since = ws.query_params.get("since")
            if since is not None:
                _replay_since(eng, s, conn, user.id, since)
            conn.put("funds", eng.funds_dict(s, user.id))
    t1, t2 = asyncio.create_task(sender()), asyncio.create_task(receiver())
    try:
        await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for t in (t1, t2):
            t.cancel()
        hub.conns[channel].discard(conn)
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass


@router.websocket("/ws/market")
async def ws_market(ws: WebSocket):
    await _serve(ws, "market")


@router.websocket("/ws/user")
async def ws_user(ws: WebSocket):
    await _serve(ws, "user")


@router.websocket("/ws/admin")
async def ws_admin(ws: WebSocket):
    await _serve(ws, "admin")

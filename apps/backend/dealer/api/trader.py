from __future__ import annotations

import time
import uuid

from fastapi import APIRouter, Depends, Header, Query, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import now_ms
from ..engine import explain
from ..errors import ApiError
from ..instruments import INSTRUMENTS, SYMBOLS
from ..models import (Account, Fill, Holding, LedgerEntry, LedgerJournal, LedgerAccount, Order, OrderEvent, Watchlist)
from ..money import ZERO, d, fs
from .deps import Ctx, body_hash, get_db, get_engine, trader, trader_only
from .schemas import OrderIn, PreviewIn, WatchlistIn
from . import serializers as ser

router = APIRouter(tags=["trader"])


def _sym(sym: str) -> str:
    sym = sym.upper()
    if sym not in INSTRUMENTS:
        raise ApiError("NOT_FOUND", "Unknown instrument")
    return sym


@router.get("/instruments")
async def instruments(request: Request, ctx: Ctx = Depends(trader)):
    eng = get_engine(request)
    return [ser.instrument_dict(eng, s) for s in SYMBOLS]


@router.get("/replay/clock")
async def clock(request: Request, ctx: Ctx = Depends(trader)):
    return get_engine(request).clock_dict()


@router.get("/market/{sym}")
async def market(sym: str, request: Request, ctx: Ctx = Depends(trader)):
    return ser.market_snapshot(get_engine(request), _sym(sym))


@router.get("/market/{sym}/candles")
async def candles(sym: str, request: Request, tf: str = Query("1m", pattern="^(5s|1m|5m|15m)$"),
                  limit: int = Query(300, ge=1, le=1000), ctx: Ctx = Depends(trader)):
    eng = get_engine(request)
    sym = _sym(sym)
    inst = INSTRUMENTS[sym]
    secs = {"5s": 5, "1m": 60, "5m": 300, "15m": 900}[tf]
    rows = eng.store.candles(eng.sess, sym, eng.es["idx"], eng.es["session_no"], secs, limit)
    dp = inst.price_dp
    return [{"t": r["t"], "o": fs(d(repr(r["o"])), dp), "h": fs(d(repr(r["h"])), dp), "l": fs(d(repr(r["l"])), dp),
             "c": fs(d(repr(r["c"])), dp), "v": fs(d(repr(round(r["v"], 6))), inst.qty_dp)} for r in rows]


@router.get("/market/{sym}/trades")
async def trades(sym: str, request: Request, limit: int = Query(50, ge=1, le=200), ctx: Ctx = Depends(trader)):
    eng = get_engine(request)
    sym = _sym(sym)
    inst = INSTRUMENTS[sym]
    rows = eng.store.trades(eng.sess, sym, eng.es["idx"], eng.es["session_no"], limit)
    return [{"t_ms": r["t_ms"], "price": fs(d(repr(r["price"])), inst.price_dp),
             "qty": fs(d(repr(round(r["qty"], 6))), inst.qty_dp), "side": r["side"]} for r in rows]


@router.get("/news/{sym}")
async def news(sym: str, request: Request, limit: int = Query(20, ge=1, le=100), ctx: Ctx = Depends(trader)):
    eng = get_engine(request)
    sym = _sym(sym)
    i = eng.es["idx"]
    items = [n for n in eng.store.news_items(eng.sess, sym, eng.es["session_no"]) if n["idx"] <= i]
    items.reverse()
    out = []
    for n in items[:limit]:
        out.append({"id": n["id"], "headline": n["headline"], "source": n["source"],
                    "published_ms": eng.store.hist_ts(eng.sess, n["idx"]),
                    "sentiment": {"label": n["label"], "score": f"{n['score']:.2f}"}, "illustrative": True})
    return out


@router.get("/watchlist")
def get_watchlist(ctx: Ctx = Depends(trader), db: Session = Depends(get_db)):
    rows = db.execute(select(Watchlist).where(Watchlist.user_id == ctx.user.id).order_by(Watchlist.position)).scalars()
    return {"symbols": [r.symbol for r in rows]}


@router.put("/watchlist")
async def put_watchlist(body: WatchlistIn, request: Request, ctx: Ctx = Depends(trader)):
    syms = []
    for s_ in body.symbols:
        s_ = s_.upper()
        if s_ not in INSTRUMENTS:
            raise ApiError("VALIDATION_ERROR", f"unknown symbol {s_}")
        if s_ not in syms:
            syms.append(s_)
    eng = get_engine(request)

    def fn(s: Session, uid: int, syms: list):
        for r in s.execute(select(Watchlist).where(Watchlist.user_id == uid)).scalars():
            s.delete(r)
        s.flush()
        for i, sy in enumerate(syms):
            s.add(Watchlist(user_id=uid, symbol=sy, position=i))
        return {"symbols": syms}
    return await eng.call(fn, ctx.user.id, syms)


# ---------------------------------------------------------------- orders
@router.post("/orders/preview")
async def preview(body: PreviewIn, request: Request, ctx: Ctx = Depends(trader_only), db: Session = Depends(get_db)):
    eng = get_engine(request)
    return eng.preview(db, ctx.user.id, body.model_dump())


@router.post("/orders")
async def place_order(body: OrderIn, request: Request, idempotency_key: str | None = Header(default=None),
                      ctx: Ctx = Depends(trader_only)):
    if not idempotency_key or len(idempotency_key) > 64:
        raise ApiError("VALIDATION_ERROR", "Idempotency-Key header (uuid) is required")
    if body.type == "LIMIT" and body.limit_price is None:
        raise ApiError("VALIDATION_ERROR", "limit_price is required for LIMIT orders")
    eng = get_engine(request)
    data = body.model_dump()
    h = body_hash({k: (str(v) if v is not None else None) for k, v in data.items()})
    return await eng.call(eng.cmd_place_order, ctx.user.id, data, idempotency_key, h)


@router.get("/orders")
def list_orders(request: Request, status: str = Query("all", pattern="^(open|all)$"), limit: int = Query(50, ge=1, le=200),
                cursor: str | None = None, ctx: Ctx = Depends(trader), db: Session = Depends(get_db)):
    eng = request.app.state.engine
    q = select(Order).where(Order.user_id == ctx.user.id)
    if status == "open":
        q = q.where(Order.type == "LIMIT", Order.status.in_(("open", "partly_filled")))
    if cursor:
        try:
            q = q.where(Order.engine_seq < int(cursor))
        except ValueError:
            raise ApiError("VALIDATION_ERROR", "bad cursor")
    rows = db.execute(q.order_by(Order.engine_seq.desc()).limit(limit + 1)).scalars().all()
    nxt = str(rows[limit - 1].engine_seq) if len(rows) > limit else None
    return {"items": [eng._order_dict(db, o) for o in rows[:limit]], "next_cursor": nxt}


@router.get("/orders/{oid}")
def get_order(oid: str, request: Request, ctx: Ctx = Depends(trader), db: Session = Depends(get_db)):
    eng = request.app.state.engine
    o = db.get(Order, oid)
    if o is None or o.user_id != ctx.user.id:
        raise ApiError("NOT_FOUND", "Order not found")
    ev = db.execute(select(OrderEvent).where(OrderEvent.order_id == oid).order_by(OrderEvent.id)).scalars()
    return {"order": eng._order_dict(db, o),
            "timeline": [{"t_ms": e.t_ms, "event": e.event, "detail": e.detail} for e in ev]}


@router.delete("/orders/{oid}")
async def cancel_order(oid: str, request: Request, ctx: Ctx = Depends(trader)):
    eng = get_engine(request)
    return await eng.call(eng.cmd_cancel_order, ctx.user.id, oid)


# ---------------------------------------------------------------- portfolio
@router.get("/holdings")
async def holdings(request: Request, ctx: Ctx = Depends(trader_only), db: Session = Depends(get_db)):
    eng = get_engine(request)
    items, tv, tp = [], ZERO, ZERO
    for h in db.execute(select(Holding).where(Holding.user_id == ctx.user.id, Holding.qty > 0)).scalars():
        inst = INSTRUMENTS[h.symbol]
        px = eng.mark(h.symbol)
        val = h.qty * px
        pnl = val - h.cost
        sess, i = eng.sess, eng.es["idx"]
        st = eng.store.stats(sess, h.symbol, i) if h.symbol in sess.data else None
        dchg = h.qty * (px - d(repr(st["prev_close"]))) if st else ZERO
        items.append({"symbol": h.symbol, "qty": fs(h.qty, inst.qty_dp), "avg_price": fs(h.cost / h.qty, inst.price_dp),
                      "last_price": fs(px, inst.price_dp), "value": fs(val, 2), "pnl": fs(pnl, 2),
                      "pnl_pct": fs(pnl / h.cost * 100 if h.cost else ZERO, 2), "day_change": fs(dchg, 2)})
        tv += val
        tp += pnl
    entries = db.execute(select(LedgerEntry.credit, LedgerEntry.debit)
                         .join(LedgerAccount, LedgerAccount.id == LedgerEntry.account_id)
                         .where(LedgerAccount.code == f"USER:{ctx.user.id}:REALISED_PNL"))
    realised = sum((credit - debit for credit, debit in entries), ZERO)
    return {"items": items, "total_value": fs(tv, 2), "total_pnl": fs(tp, 2),
            "realised_before_fees": fs(realised or ZERO, 2)}


@router.get("/funds")
async def funds(request: Request, ctx: Ctx = Depends(trader_only), db: Session = Depends(get_db)):
    return get_engine(request).funds_dict(db, ctx.user.id)


@router.get("/funds/statement")
def statement(limit: int = Query(50, ge=1, le=200), cursor: str | None = None, ctx: Ctx = Depends(trader),
              db: Session = Depends(get_db)):
    acct = db.execute(select(LedgerAccount).where(LedgerAccount.code == f"USER:{ctx.user.id}:CASH")).scalar_one_or_none()
    if acct is None:
        return {"items": [], "next_cursor": None}
    q = (select(LedgerEntry, LedgerJournal).join(LedgerJournal, LedgerJournal.id == LedgerEntry.journal_id)
         .where(LedgerEntry.account_id == acct.id))
    if cursor:
        try:
            q = q.where(LedgerJournal.id < int(cursor))
        except ValueError:
            raise ApiError("VALIDATION_ERROR", "bad cursor")
    rows = db.execute(q.order_by(LedgerJournal.id.desc(), LedgerEntry.id.desc()).limit(limit * 4 + 8)).all()
    by_j: dict[int, dict] = {}
    order: list[int] = []
    for e, j in rows:
        if j.id not in by_j:
            by_j[j.id] = {"j": j, "amount": ZERO, "bal": e.balance_after}
            order.append(j.id)
            if len(order) > limit + 1:
                break
        by_j[j.id]["amount"] += e.debit - e.credit
    items = []
    for jid in order[:limit]:
        r = by_j[jid]
        j = r["j"]
        typ = {"TRADE": "sell" if r["amount"] > 0 else "buy", "FUNDING": "funding", "RESET": "reset"}.get(j.kind, j.kind.lower())
        ref = j.ref_type + ":" + j.ref_id if j.ref_type else j.kind
        if j.kind == "TRADE":
            f = db.get(Fill, int(j.ref_id))
            ref = f.order_id if f else ref
        items.append({"t_ms": j.created_ms, "type": typ, "amount": fs(r["amount"], 2), "balance_after": fs(r["bal"] or ZERO, 2),
                      "ref": ref})
    return {"items": items, "next_cursor": str(order[limit - 1]) if len(order) > limit else None}


@router.post("/funds/reset")
async def funds_reset(request: Request, ctx: Ctx = Depends(trader_only)):
    eng = get_engine(request)
    return await eng.call(eng.cmd_funds_reset, ctx.user.id, ctx.user.email)


@router.get("/trades/{fill_id}")
def trade(fill_id: int, ctx: Ctx = Depends(trader), db: Session = Depends(get_db)):
    f = db.get(Fill, fill_id)
    if f is None or f.user_id != ctx.user.id:
        raise ApiError("NOT_FOUND", "Trade not found")
    return explain.trade_public(db, f)

from __future__ import annotations

import time
from collections import defaultdict
from decimal import Decimal

from fastapi import APIRouter, Body, Depends, Query, Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import now_ms
from ..engine import explain, ledger
from ..errors import ApiError
from ..instruments import INSTRUMENTS, SYMBOLS
from ..models import (Account, Alert, AuditLog, CapitalEvent, Fill, HouseInventory, HouseState, Order, PnlSnapshot,
                      RestockEvent, SessionRow, TradeMarkout, User)
from ..money import ZERO, d, fs, q8
from ..quoter.model import ModelHolder, scan_models
from ..security import limiter, verify_password
from ..config import settings
from fastapi.concurrency import run_in_threadpool
from . import serializers as ser
from .deps import Ctx, admin, client_ip, get_db, get_engine
from .schemas import (CapitalIn, FlagIn, KillIn, LimitsIn, NewsToggleIn, QuoterIn, ReplayIn, RestockIn)

router = APIRouter(prefix="/admin", tags=["admin"])

_ucache: dict = {"t": 0.0, "v": None}


def _unexplained(eng, db: Session) -> tuple[Decimal, Decimal]:
    """(unexplained, ledger_net) cached for 2 s (it scans the ledger)."""
    now = time.monotonic()
    if _ucache["v"] is None or now - _ucache["t"] > 2.0 or _ucache["k"] != eng.es["seq"]:
        ln = eng.ledger_net(db)
        _ucache.update(t=now, v=(ln - eng.acc["seam"] - eng.net_attr(), ln), k=eng.es["seq"])
    return _ucache["v"]


def alert_dict(a: Alert) -> dict:
    return {"id": a.id, "t_ms": a.t_ms, "severity": a.severity, "kind": a.kind, "message": a.message,
            "acked": a.ack_ms is not None, "ack_by": a.ack_by}


def inv_items(eng, db: Session) -> list[dict]:
    out = []
    for hi in db.execute(select(HouseInventory).order_by(HouseInventory.symbol)).scalars():
        inst = INSTRUMENTS[hi.symbol]
        mark = eng.mark(hi.symbol)
        zmax, zmin = eng.L("max_inventory", hi.symbol), eng.L("min_inventory", hi.symbol)
        avg = hi.value / hi.qty if hi.qty else ZERO
        out.append({"symbol": hi.symbol, "qty": fs(hi.qty, inst.qty_dp), "avg_cost": fs(avg, inst.price_dp),
                    "mark": fs(mark, inst.price_dp), "value": fs(hi.qty * mark, 2),
                    "unrealised": fs(hi.qty * mark - hi.value, 2), "limit_min": fs(zmin, inst.qty_dp),
                    "limit_max": fs(zmax, inst.qty_dp),
                    "utilisation_pct": fs(hi.qty / zmax * 100 if zmax else ZERO, 1)})
    return out


def _status(eng) -> dict:
    return {"feed": eng.clock_dict()["feed"], "quoter_mode": eng.es["quoter_mode"],
            "model_version": eng.holder.version if (eng.holder.loaded and eng.es["quoter_mode"] == "model") else eng.rule.version,
            "kill_switch": eng.es["kill_switch"], "risk_halt": eng.es["risk_halt"],
            "replay_status": eng.clock_dict()["status"], "speed": eng.es["speed"],
            "data_age_ms": int(eng.store.health().get("age_ms", eng.meters["data_age_ms"])), "fallback_count": eng.fallback_count,
            "data_source": eng.store.source_label, "data_synthetic": eng.store.synthetic,
            "symbols_with_data": sorted(eng.sess.data), "run_id": eng.es["run_id"],
            "session_label": eng.session_label(), "news_on": eng.es["news_on"], "news": eng.news_status(), "ledger_ok": eng.ledger_status.get("ok", True),
            "historical_date": eng.sess.label, "active_model": eng.es["active_model"]}


@router.get("/overview")
async def overview(request: Request, ctx: Ctx = Depends(admin), db: Session = Depends(get_db)):
    eng = get_engine(request)
    unexpl, _ = _unexplained(eng, db)
    a = eng.acc
    hs = db.get(HouseState, 1)
    fills = db.execute(select(func.count(Fill.id), func.coalesce(func.count(Fill.id), 0))
                       .where(Fill.run_id == eng.es["run_id"], Fill.session_no == eng.es["session_no"])).one()
    vol = sum((f.qty * f.price for f in db.execute(select(Fill).where(Fill.run_id == eng.es["run_id"],
                                                                      Fill.session_no == eng.es["session_no"])).scalars()), ZERO)
    snaps = db.execute(select(PnlSnapshot).order_by(PnlSnapshot.id.desc()).limit(300)).scalars().all()[::-1]
    alerts = db.execute(select(Alert).where(Alert.ack_ms.is_(None)).order_by(Alert.id.desc()).limit(20)).scalars().all()
    return {"net_profit": fs(eng.net_attr(), 2), "spread_earned": fs(a["spread"], 2), "inventory_effect": fs(a["inv_effect"], 2),
            "fees": fs(a["fees"], 2), "restock_cost": fs(a["restock_cost"], 2), "unexplained": fs(unexpl, 2),
            "equity": fs(eng._equity(db), 2), "cash": fs(hs.cash, 2), "inventory": inv_items(eng, db),
            "fills_today": fills[0], "volume_today": fs(vol, 2), "status": _status(eng),
            "alerts": [alert_dict(x) for x in alerts],
            "series": {"t": [x.wall_ms for x in snaps], "net_profit": [fs(x.net, 2) for x in snaps],
                       "inventory": [fs(x.inv_value, 2) for x in snaps]}}


@router.get("/inventory")
async def inventory(request: Request, ctx: Ctx = Depends(admin), db: Session = Depends(get_db)):
    eng = get_engine(request)
    snaps = db.execute(select(PnlSnapshot).order_by(PnlSnapshot.id.desc()).limit(300)).scalars().all()[::-1]
    restocks = db.execute(select(RestockEvent).order_by(RestockEvent.id.desc()).limit(100)).scalars().all()
    tq = {sym: ZERO for sym in SYMBOLS}
    return {"items": inv_items(eng, db),
            "series": [{"t_ms": x.wall_ms, "qty": fs(sum((d(v) for v in (x.inv_json or {}).values()), ZERO), 3),
                        "value": fs(x.inv_value, 2), "by_symbol": x.inv_json or {}} for x in snaps],
            "restocks": [{"t_ms": r.t_ms, "kind": r.kind, "symbol": r.symbol, "qty": fs(r.qty, INSTRUMENTS[r.symbol].qty_dp),
                          "price": fs(r.price, INSTRUMENTS[r.symbol].price_dp), "fee": fs(r.fee, 2), "cost": fs(r.cost, 2)}
                         for r in restocks]}


def _pnl_row(label, a, b):
    sp, ie, fe, rc = b["spread"] - a["spread"], b["inv"] - a["inv"], b["fees"] - a["fees"], b["rc"] - a["rc"]
    return {"label": label, "spread_earned": fs(sp, 2), "inventory_effect": fs(ie, 2), "fees": fs(fe, 2),
            "restock_cost": fs(rc, 2), "net": fs(sp + ie + fe - rc, 2), "seam_adjustment": fs(b["seam"] - a["seam"], 2)}


@router.get("/pnl")
async def pnl(request: Request, by: str = Query("session", pattern="^(session|hour)$"), ctx: Ctx = Depends(admin),
              db: Session = Depends(get_db)):
    eng = get_engine(request)
    snaps = db.execute(select(PnlSnapshot).order_by(PnlSnapshot.id)).scalars().all()
    def pt(x):
        return {"spread": x.spread, "inv": x.inv_effect, "fees": x.fees, "rc": x.restock_cost, "seam": x.seam,
                "net": x.net}
    cur = {"spread": eng.acc["spread"], "inv": eng.acc["inv_effect"], "fees": eng.acc["fees"],
           "rc": eng.acc["restock_cost"], "seam": eng.acc["seam"], "net": eng.net_attr()}
    pts = [((x.run_id, x.session_no, (x.display_ts_ms // 3_600_000)), pt(x), x) for x in snaps]
    pts.append(((eng.es["run_id"], eng.es["session_no"], eng.display_ts() // 3_600_000), cur, None))
    rows = []
    def key_of(k):
        return k[:2] if by == "session" else k
    groups: dict = {}
    gorder = []
    for k, p, x in pts:
        kk = key_of(k)
        if kk not in groups:
            groups[kk] = {"end": p}
            gorder.append(kk)
        groups[kk]["end"] = p
    prev = {k: ZERO for k in cur}
    for kk in gorder:
        end = groups[kk]["end"]
        if by == "session":
            label = f"Run {kk[0]} Day {kk[1] + 1}"
        else:
            hh = (kk[2] * 3_600_000) % 86_400_000 // 3_600_000
            label = f"Run {kk[0]} Day {kk[1] + 1} {hh:02d}:00"
        rows.append(_pnl_row(label, prev, end))
        prev = end
    total = _pnl_row("total", {k: ZERO for k in cur}, cur)
    unexpl, ln = _unexplained(eng, db)
    total["unexplained"] = fs(unexpl, 2)
    total["ledger_net"] = fs(ln - eng.acc["seam"], 2)
    peak, dd = None, ZERO
    cap = d(eng.session_open.get("equity", "1")) or d(1)
    for x in snaps:
        peak = x.net if peak is None else max(peak, x.net)
        dd = max(dd, peak - x.net)
    bal, _j = ledger.balances(db)
    realised = -bal.get("HOUSE:TRADING_PNL", ZERO) - bal.get("HOUSE:FEES_INCOME", ZERO)
    unreal = sum((hi.qty * eng.mark(hi.symbol) - hi.value for hi in db.execute(select(HouseInventory)).scalars()), ZERO)
    return {"rows": rows, "total": total, "drawdown_pct": fs(dd / cap * 100, 2),
            "series": [{"t_ms": x.wall_ms, "net": fs(x.net, 2)} for x in snaps[-500:]],
            "accounting_view": {"realised_incl_fees": fs(realised, 2), "unrealised": fs(unreal, 2),
                                "seam_adjustment": fs(-bal.get("HOUSE:ROLLOVER_REVAL", ZERO), 2),
                                "total": fs(realised + unreal, 2)}}


@router.get("/capital")
async def capital(request: Request, ctx: Ctx = Depends(admin), db: Session = Depends(get_db)):
    eng = get_engine(request)
    hs = db.get(HouseState, 1)
    sv = sum((hi.qty * eng.mark(hi.symbol) for hi in db.execute(select(HouseInventory)).scalars()), ZERO)
    ev = db.execute(select(CapitalEvent).order_by(CapitalEvent.id.desc()).limit(100)).scalars().all()
    return {"cash": fs(hs.cash, 2), "reserved": "0.00", "stock_value": fs(sv, 2), "equity": fs(hs.cash + sv, 2),
            "low_cash_alert_level": fs(eng.L("low_cash_alert_level"), 2),
            "events": [{"id": e.id, "t_ms": e.t_ms, "type": e.type, "amount": fs(e.amount, 2), "admin": e.admin,
                        "reason": e.reason} for e in ev]}


@router.post("/capital")
async def post_capital(body: CapitalIn, request: Request, ctx: Ctx = Depends(admin)):
    eng = get_engine(request)
    return await eng.call(eng.cmd_capital, ctx.user.email, body.amount, body.type, body.reason)


@router.get("/risk")
async def risk(request: Request, ctx: Ctx = Depends(admin), db: Session = Depends(get_db)):
    eng = get_engine(request)
    lim = eng.limits
    daily = eng.daily_pnl(db)
    maxl = eng.L("max_daily_loss")
    util = {}
    breaches = []
    for hi in db.execute(select(HouseInventory)).scalars():
        zmax = eng.L("max_inventory", hi.symbol)
        util[hi.symbol] = fs(hi.qty / zmax * 100 if zmax else ZERO, 1)
        if zmax and hi.qty >= zmax:
            breaches.append(f"{hi.symbol}: inventory at maximum")
    if eng.es["kill_switch"]:
        breaches.append("Kill switch engaged")
    if eng.es["risk_halt"]:
        breaches.append(f"Halted: {eng.es['risk_halt']}")
    wall = now_ms()
    olm = sum(len([t for t in dq if wall - t < 60_000]) for dq in eng.order_times.values())
    return {"limits": lim,
            "usage": {"daily_pnl": fs(daily, 2), "daily_loss_used_pct": fs(max(ZERO, -daily) / maxl * 100 if maxl else ZERO, 1),
                      "inventory_utilisation_pct": util, "orders_last_min": olm,
                      "house_cash": fs(db.get(HouseState, 1).cash, 2)},
            "breaches": breaches,
            "meters": {"data_age_ms": int(eng.store.health().get("age_ms", eng.meters["data_age_ms"])), "inference_ms": round(eng.meters["inference_ms"], 2),
                       "step_ms": round(eng.meters["step_ms"], 2)}}


@router.put("/limits")
async def put_limits(body: LimitsIn, request: Request, ctx: Ctx = Depends(admin)):
    eng = get_engine(request)
    return await eng.call(eng.cmd_set_limits, ctx.user.email, body.limits, body.reason)


@router.get("/quotes/live")
async def quotes_live(request: Request, symbol: str = "BTC", ctx: Ctx = Depends(admin)):
    eng = get_engine(request)
    sym = symbol.upper()
    if sym not in INSTRUMENTS:
        raise ApiError("NOT_FOUND", "Unknown instrument")
    inst = INSTRUMENTS[sym]
    rec = eng.sym[sym].live
    dec = eng.decision_log.get(sym, {})
    mk = dec.get("market") or {}
    sig = dec.get("signals") or {}
    return {"symbol": sym, "quote": ser.quote_dict(rec, inst), "raw_quote": dec.get("raw") or {},
            "adjustments": dec.get("adjustments") or [],
            "reference": {"best_bid": mk.get("bid"), "best_ask": mk.get("ask"), "mid": fs(rec.mid) if rec else None},
            "signals": sig,
            "model": {"mode": (dec.get("model") or {}).get("mode"), "version": (dec.get("model") or {}).get("version"),
                      "latency_ms": (dec.get("model") or {}).get("latency_ms"),
                      "fallback_reason": (dec.get("model") or {}).get("fallback_reason"),
                      "news": (dec.get("model") or {}).get("news")}}


@router.post("/quoter")
async def quoter(body: QuoterIn, request: Request, ctx: Ctx = Depends(admin)):
    eng = get_engine(request)
    return await eng.call(eng.cmd_quoter, ctx.user.email, body.mode)


@router.post("/kill")
async def kill(body: KillIn, request: Request, ctx: Ctx = Depends(admin)):
    eng = get_engine(request)
    limiter.check(f"kill:{ctx.user.id}", settings.rl_kill_per_min, 60)     # password oracle guard
    if not await run_in_threadpool(verify_password, ctx.user.password_hash, body.password):
        raise ApiError("FORBIDDEN", "Password check failed")
    return await eng.call(eng.cmd_kill, ctx.user.email, body.reason)


@router.post("/resume")
async def resume(request: Request, ctx: Ctx = Depends(admin)):
    eng = get_engine(request)
    return await eng.call(eng.cmd_resume, ctx.user.email)


@router.post("/restock")
async def restock(body: RestockIn, request: Request, ctx: Ctx = Depends(admin)):
    eng = get_engine(request)
    sym = body.symbol.upper()
    if sym not in INSTRUMENTS:
        raise ApiError("VALIDATION_ERROR", "unknown symbol")
    return await eng.call(eng.cmd_restock, ctx.user.email, sym, body.qty, False)


@router.post("/destock")
async def destock(body: RestockIn, request: Request, ctx: Ctx = Depends(admin)):
    eng = get_engine(request)
    sym = body.symbol.upper()
    if sym not in INSTRUMENTS:
        raise ApiError("VALIDATION_ERROR", "unknown symbol")
    return await eng.call(eng.cmd_restock, ctx.user.email, sym, body.qty, True)


@router.post("/replay")
async def replay(body: ReplayIn, request: Request, ctx: Ctx = Depends(admin)):
    eng = get_engine(request)
    return await eng.call(eng.cmd_replay, ctx.user.email, body.action, body.speed, body.reset_users)


@router.post("/news/toggle")
async def news_toggle(body: NewsToggleIn, request: Request, ctx: Ctx = Depends(admin)):
    eng = get_engine(request)
    return await eng.call(eng.cmd_news_toggle, ctx.user.email, body.on)


@router.get("/models")
async def models(request: Request, ctx: Ctx = Depends(admin)):
    eng = get_engine(request)
    out = [{"id": "rule", "name": eng.rule.name, "kind": "rule", "created": None,
            "metrics": {}, "active": eng.es["active_model"] is None, "path": "dealer.quoter.rule",
            "news": {"enabled": False, "scope": "none", "source": "", "backend": ""}}]
    for m in scan_models():
        out.append({"id": m["id"], "name": m["name"], "kind": m["kind"], "created": m["created"], "metrics": m["metrics"],
                    "active": eng.es["active_model"] == m["id"], "path": m["path"], "news": m["news"]})
    return out


@router.post("/models/{mid}/activate")
async def activate(mid: str, request: Request, ctx: Ctx = Depends(admin)):
    eng = get_engine(request)
    if mid != "rule" and not any(m["id"] == mid for m in scan_models()):
        raise ApiError("NOT_FOUND", "Model not found")
    prepared = ModelHolder()
    if mid != "rule":
        # torch import + weight loading takes seconds: do it on a worker thread, never on the event loop / engine task
        ok, msg = await run_in_threadpool(prepared.load, mid)
        if not ok:
            raise ApiError("VALIDATION_ERROR", msg)
    return await eng.call(eng.cmd_activate_model, ctx.user.email, mid, prepared)


# ---------------------------------------------------------------- logs
def _reject_row(o: Order) -> dict:
    inst = INSTRUMENTS[o.symbol]
    return {"fill_id": f"order:{o.id}", "order_id": o.id, "kind": "rejected_order", "t_ms": o.replay_ts_ms or o.created_ms,
            "user": f"U-{o.user_id}", "symbol": o.symbol, "side": o.side, "qty": fs(o.qty, inst.qty_dp),
            "price": fs(o.limit_price, inst.price_dp) if o.limit_price is not None else "", "spread_earned": "0.0000",
            "pnl_1m": None, "reason_code": o.reason_code,
            "summary": f"User U-{o.user_id} {o.type} {o.side} {fs(o.qty, inst.qty_dp)} {o.symbol} REJECTED: {o.reason_code}",
            "flagged": False}


def _cur(cursor: str | None):
    """cursor = "<created_ms>:<f|o>:<id>" -> sort key (ms, rank, id); fills rank 1, rejected orders rank 0."""
    if not cursor:
        return None
    try:
        ms, kind, i = cursor.split(":", 2)
        if kind not in ("f", "o"):
            raise ValueError
        return (int(ms), 1 if kind == "f" else 0, int(i))
    except ValueError:
        raise ApiError("VALIDATION_ERROR", "bad cursor")


@router.get("/logs")
def logs(outcome: str | None = None, side: str | None = None, min_pnl: str | None = None, flagged: bool | None = None,
         limit: int = Query(50, ge=1, le=200), cursor: str | None = None, symbol: str | None = None,
         ctx: Ctx = Depends(admin), db: Session = Depends(get_db)):
    """Fills (newest first) merged with REJECTED orders (rows with fill_id "order:<uuid>", kind "rejected_order").
    outcome=rejected -> only rejected orders; outcome=filled|partly_filled|cancelled -> only fills of orders in that status;
    min_pnl/flagged apply to fills only (so they hide rejected orders)."""
    sd = None
    if side:
        sd = side.upper()
        if sd not in ("BUY", "SELL"):
            raise ApiError("VALIDATION_ERROR", "side must be BUY or SELL")
    mp = None
    if min_pnl not in (None, ""):
        try:
            mp = Decimal(min_pnl)
            if not mp.is_finite():
                raise ValueError
        except Exception:  # noqa: BLE001
            raise ApiError("VALIDATION_ERROR", "min_pnl must be a number")
    ck = _cur(cursor)
    want_fills = outcome != "rejected"
    want_rej = (outcome in (None, "", "rejected")) and mp is None and flagged is None
    cands: list[tuple[tuple, dict]] = []
    if want_fills:
        q = select(Fill)
        if sd:
            q = q.where(Fill.side == sd)
        if flagged is not None:
            q = q.where(Fill.flagged == flagged)
        if symbol:
            q = q.where(Fill.symbol == symbol.upper())
        if outcome:
            q = q.join(Order, Order.id == Fill.order_id).where(Order.status == outcome)
        if ck:
            q = q.where(Fill.created_ms <= ck[0])
        n = 0
        for f in db.execute(q.order_by(Fill.created_ms.desc(), Fill.id.desc()).limit(limit * 3 + 1 + (50 if ck else 0))).scalars():
            key = (f.created_ms, 1, f.id)
            if ck and key >= ck:
                continue
            mo, _ = explain.markouts(db, f.id)
            if mp is not None and f.spread_earned < mp:
                continue
            cands.append((key, {**explain.log_row(f, mo), "kind": "fill", "_c": f"{f.created_ms}:f:{f.id}"}))
            n += 1
            if n > limit:
                break
    if want_rej:
        q = select(Order).where(Order.status == "rejected")
        if sd:
            q = q.where(Order.side == sd)
        if symbol:
            q = q.where(Order.symbol == symbol.upper())
        if ck:
            q = q.where(Order.created_ms <= ck[0])
        n = 0
        for o in db.execute(q.order_by(Order.created_ms.desc(), Order.engine_seq.desc()).limit(limit + 1 + (50 if ck else 0))).scalars():
            key = (o.created_ms, 0, o.engine_seq)
            if ck and key >= ck:
                continue
            cands.append((key, {**_reject_row(o), "_c": f"{o.created_ms}:o:{o.engine_seq}"}))
            n += 1
            if n > limit:
                break
    cands.sort(key=lambda x: x[0], reverse=True)
    page = cands[:limit]
    nxt = page[-1][1]["_c"] if len(cands) > limit and page else None
    for _, r in page:
        r.pop("_c", None)
    return {"items": [r for _, r in page], "next_cursor": nxt}


@router.get("/logs/{fill_id}")
def log_detail(fill_id: str, ctx: Ctx = Depends(admin), db: Session = Depends(get_db)):
    if fill_id.startswith("order:"):
        o = db.get(Order, fill_id[6:])
        if o is None or o.status != "rejected":
            raise ApiError("NOT_FOUND", "Order not found")
        return explain.rejected_detail(db, o)
    try:
        fid = int(fill_id)
    except ValueError:
        raise ApiError("NOT_FOUND", "Fill not found")
    f = db.get(Fill, fid)
    if f is None:
        raise ApiError("NOT_FOUND", "Fill not found")
    return explain.log_detail(db, f)


@router.post("/logs/{fill_id}/flag")
async def flag(fill_id: int, body: FlagIn, request: Request, ctx: Ctx = Depends(admin)):
    eng = get_engine(request)
    return await eng.call(eng.cmd_flag, ctx.user.email, fill_id, body.note)


# ---------------------------------------------------------------- users / audit / alerts
def user_admin_dict(u: User, a: Account | None) -> dict:
    now = now_ms()
    status = "locked" if u.locked_until_ms > now else u.status
    return {"id": u.id, "email": u.email, "display_name": u.display_name, "role": u.role, "status": status,
            "failed_logins": u.failed_logins, "locked_until_ms": u.locked_until_ms or None,
            "created_at_ms": u.created_at_ms, "last_seen_ms": u.last_seen_ms or None,
            "cash": fs(a.cash, 2) if a else None}


@router.get("/users")
def users(ctx: Ctx = Depends(admin), db: Session = Depends(get_db)):
    out = []
    for u in db.execute(select(User).order_by(User.id)).scalars():
        out.append(user_admin_dict(u, db.get(Account, u.id)))
    return out


def _user_cmd(kind: str):
    def fn(s: Session, admin_email: str, uid: int, ip: str):
        u = s.get(User, uid)
        if u is None:
            raise ApiError("NOT_FOUND", "User not found")
        return u
    return fn


@router.post("/users/{uid}/{action}")
async def user_action(uid: int, action: str, request: Request, ctx: Ctx = Depends(admin)):
    if action not in ("disable", "enable", "unlock", "reset"):
        raise ApiError("NOT_FOUND", "Unknown action")
    eng = get_engine(request)
    ip = client_ip(request)

    def fn(s: Session):
        u = s.get(User, uid)
        if u is None:
            raise ApiError("NOT_FOUND", "User not found")
        if action == "disable":
            if u.id == ctx.user.id:
                raise ApiError("VALIDATION_ERROR", "You cannot disable your own account")
            u.status = "disabled"
            for r in s.execute(select(SessionRow).where(SessionRow.user_id == uid)).scalars():
                s.delete(r)
            for o in s.execute(select(Order).where(Order.user_id == uid, Order.status.in_(("open", "partly_filled")))).scalars():
                eng._close_order(s, o, "cancelled", "ACCOUNT_DISABLED", "Cancelled: account disabled")
        elif action == "enable":
            u.status = "active"
        elif action == "unlock":
            u.locked_until_ms, u.failed_logins = 0, 0
        elif action == "reset":
            if u.role != "trader":
                raise ApiError("VALIDATION_ERROR", "Only trader accounts have funds")
            eng.cmd_funds_reset(s, uid, ctx.user.email, enforce_limit=False)
        eng._audit(s, ctx.user.email, f"user_{action}", f"user:{uid}", ip=ip)
        return user_admin_dict(u, s.get(Account, uid))
    return await eng.call(fn)


@router.get("/audit")
def audit(limit: int = Query(50, ge=1, le=200), cursor: str | None = None, ctx: Ctx = Depends(admin),
          db: Session = Depends(get_db)):
    q = select(AuditLog)
    if cursor:
        try:
            q = q.where(AuditLog.id < int(cursor))
        except ValueError:
            raise ApiError("VALIDATION_ERROR", "bad cursor")
    rows = db.execute(q.order_by(AuditLog.id.desc()).limit(limit + 1)).scalars().all()
    return {"items": [{"id": r.id, "t_ms": r.t_ms, "actor": r.actor, "action": r.action, "entity": r.entity,
                       "before": r.before_json, "after": r.after_json, "reason": r.reason, "ip": r.ip}
                      for r in rows[:limit]],
            "next_cursor": str(rows[limit - 1].id) if len(rows) > limit else None}


@router.get("/alerts")
def alerts(limit: int = Query(100, ge=1, le=500), ctx: Ctx = Depends(admin), db: Session = Depends(get_db)):
    rows = db.execute(select(Alert).order_by(Alert.id.desc()).limit(limit)).scalars().all()
    return [alert_dict(a) for a in rows]


@router.post("/alerts/{aid}/ack")
async def ack(aid: int, request: Request, ctx: Ctx = Depends(admin)):
    eng = get_engine(request)
    return await eng.call(eng.cmd_ack_alert, ctx.user.email, aid)


@router.post("/source")
async def change_source(mode: str, request: Request, ctx: Ctx = Depends(admin),
                        reason: str = Body("Operator source selection", embed=True, min_length=1, max_length=300)):
    from ..market.provider import provider
    if mode not in ("live", "demo", "replay"):
        raise ApiError("VALIDATION_ERROR", "Unknown market source")
    eng = get_engine(request)
    limiter.check(f"source:{ctx.user.id}", 6, 60)
    store = await run_in_threadpool(provider, mode)
    if mode == "replay" and store.synthetic:
        raise ApiError("VALIDATION_ERROR", "Import historical Bybit data first")
    old = await eng.call(eng.cmd_source, ctx.user.email, store, reason)
    request.app.state.store = store
    store.start()
    await old.stop()
    return eng.clock_dict()

@router.get("/predictions")
def predictions(request: Request, limit: int = Query(20, ge=1, le=100), ctx: Ctx = Depends(admin), db: Session = Depends(get_db)):
    from ..models import ModelPrediction
    rows = db.scalars(select(ModelPrediction).where(ModelPrediction.session_id == get_engine(request).feed_id).order_by(ModelPrediction.id.desc()).limit(limit))
    return [dict(id=r.id, session_id=r.session_id, symbol=r.symbol, ts_ms=r.ts_ms,
                 version=r.version, schema_hash=r.schema_hash, latency_ms=r.latency_ms,
                 fallback=r.fallback, **r.prediction) for r in rows]

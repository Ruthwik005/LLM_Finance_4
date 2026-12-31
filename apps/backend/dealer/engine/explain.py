"""Transaction explanations: deterministic templates over numbers stored at fill time. No LLM, no causal claims
about neural-net outputs (MODEL lines only list numbers)."""
from __future__ import annotations

from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..instruments import INSTRUMENTS
from ..models import Fill, Quote, TradeMarkout
from ..money import d, fs

HZ = {10: "10s", 60: "1m", 300: "5m"}


def markouts(s: Session, fill_id: int) -> tuple[dict, dict]:
    out, mids = {"10s": None, "1m": None, "5m": None}, {"10s": None, "1m": None, "5m": None}
    for m in s.execute(select(TradeMarkout).where(TradeMarkout.fill_id == fill_id)).scalars():
        k = HZ.get(m.horizon_s)
        if k and m.markout is not None:
            out[k] = fs(m.markout, 4)
            mids[k] = m.mid_after
        elif k and m.final:
            mids[k] = "n/a"
    return out, mids


def _pct(x) -> str:
    return f"{round(float(x) * 100):d}%"


def _lv(rows, inst) -> str:
    return ", ".join(f"{fs(d(z), inst.qty_dp)} @ {fs(d(p), inst.price_dp)}" for p, z in rows) or "none posted"


def log_row(f: Fill, mo: dict) -> dict:
    inst = INSTRUMENTS[f.symbol]
    fl = f.fields_json or {}
    s = f"{'bought' if f.side == 'BUY' else 'sold'} {fs(f.qty, inst.qty_dp)} {f.symbol} at {fs(f.price, inst.price_dp)}"
    return {"fill_id": f.id, "t_ms": f.hist_ts_ms, "user": fl.get("alias", f"U-{f.user_id}"), "symbol": f.symbol,
            "side": f.side, "qty": fs(f.qty, inst.qty_dp), "price": fs(f.price, inst.price_dp),
            "spread_earned": fs(f.spread_earned, 4), "pnl_1m": mo.get("1m"),
            "summary": f"User {s}; spread earned {fs(f.spread_earned, 4)}", "flagged": bool(f.flagged)}


def log_detail(s: Session, f: Fill) -> dict:
    inst = INSTRUMENTS[f.symbol]
    fl = f.fields_json or {}
    mo, mids = markouts(s, f.id)
    mkt = fl.get("market", {})
    mid = d(fl.get("mid", f.mid_at_fill))
    user_buys = f.side == "BUY"
    alias = fl.get("alias", f"U-{f.user_id}")
    inv_b, inv_a = d(fl.get("inv_before", 0)), d(fl.get("inv_after", 0))
    headline = (f"{'Sold' if user_buys else 'Bought'} {fs(f.qty, inst.qty_dp)} {f.symbol} "
                f"{'to' if user_buys else 'from'} user {alias} at {fs(f.price, inst.price_dp)} "
                f"(AI inventory {fs(inv_b, inst.qty_dp)} -> {fs(inv_a, inst.qty_dp)})")
    sections = []
    bid, ask = d(mkt.get("bid", 0)), d(mkt.get("ask", 0))
    sp_bp = float((ask - bid) / mid * 10000) if mid else 0.0
    sections.append({"kind": "FACT", "title": "Market at the time", "lines": [
        f"Best bid {fs(bid, inst.price_dp)}, best ask {fs(ask, inst.price_dp)}, mid {fs(mid, inst.price_dp)}",
        f"Market gap between buyers and sellers: {sp_bp:.2f} bp"]})
    mode = fl.get("model_mode")
    raw = fl.get("raw") or {}
    sig = fl.get("signals")
    if mode == "model":
        lines = []
        if sig:
            parts = []
            for hz in ("10s", "1m", "2m", "5m"):
                if hz in sig:
                    parts.append(f"{_pct(sig[hz]['up'])} ({hz})")
            if parts:
                lines.append("Chance of a rise: " + ", ".join(parts))
        else:
            lines.append("Signal unavailable from this model")
        if raw:
            lines.append(f"Model proposed centre {raw.get('center_bp', 0):+.2f} bp, half-spread {raw.get('half_spread_bp', 0):.2f} bp "
                         f"(model {fl.get('model_version')}, {float(fl.get('model_latency_ms') or 0):.0f} ms)")
        nw = fl.get("news") or {}
        if nw.get("on"):
            if nw.get("scope") == "market_wide":
                if nw.get("has"):
                    lines.append(f"News input was on: market-wide headline sentiment, not specific to this asset "
                                 f"(1 recent headline, sentiment score {float(nw.get('score') or 0):+.2f}).")
                else:
                    lines.append("News input was on: market-wide headline sentiment, not specific to this asset "
                                 "(no recent headline at this moment).")
            else:
                lines.append(f"News input was on: asset-matched headlines ({'1 recent headline, sentiment score ' + format(float(nw.get('score') or 0), '+.2f') if nw.get('has') else 'no recent headline'}).")
        else:
            lines.append("News input was off for this quote.")
        sections.append({"kind": "MODEL", "title": "What the model saw and output", "lines": lines,
                         "note": "Model output - not an explanation"})
    elif mode == "fallback":
        sections.append({"kind": "FACT", "title": "Quoter used", "lines": [
            f"The model did not answer in time or was invalid ({fl.get('fallback_reason')}); the rule-based quoter was used.",
            f"Rule quoter proposed centre {raw.get('center_bp', 0):+.2f} bp, half-spread {raw.get('half_spread_bp', 0):.2f} bp"]})
    else:
        sections.append({"kind": "RULE", "title": "Quoter used", "lines": [
            "Signal unavailable - rule quote used.",
            f"Rule quoter ({fl.get('model_version')}) proposed centre {raw.get('center_bp', 0):+.2f} bp, "
            f"half-spread {raw.get('half_spread_bp', 0):.2f} bp"]})
    sections.append({"kind": "RULE", "title": "Checks applied", "lines": list(fl.get("adjustments") or ["No rule data stored"])})
    posted = fl.get("posted", {"bids": [], "asks": []})
    sections.append({"kind": "FACT", "title": "Quotes posted", "lines": [
        f"Bids: {_lv(posted['bids'], inst)}", f"Asks: {_lv(posted['asks'], inst)}"], "taken": fl.get("taken")})
    res = [f"Spread earned {fs(f.spread_earned, 4)} vs mid"]
    if f.fee:
        res.append(f"User fee {fs(f.fee, 8)} VUSD (house income)")
    m1 = mo.get("1m")
    if m1 is not None and mids.get("1m") is not None:
        res.append(f"1 minute later mid was {fs(mids['1m'], inst.price_dp)} -> this trade {m1} in total")
    elif mids.get("1m") == "n/a":
        res.append("1 minute later: not available (the replay crossed a session boundary, gap or restart)")
    else:
        res.append("1 minute later: pending - replay has not reached +1 m")
    res.append(f"AI cash {fs(d(fl.get('cash_before', 0)), 2)} -> {fs(d(fl.get('cash_after', 0)), 2)}")
    sections.append({"kind": "FACT", "title": "Result", "lines": res})
    return {"fill_id": f.id, "headline": headline, "sections": sections, "mark_outs": mo,
            "mark_out_status": {k: ("done" if mo[k] is not None else ("n/a" if mids.get(k) == "n/a" else "pending")) for k in mo},
            "quote_version": f.quote_version, "model_version": fl.get("model_version"),
            "balances": {"cash_before": fs(d(fl.get("cash_before", 0)), 2), "cash_after": fs(d(fl.get("cash_after", 0)), 2),
                         "inventory_before": fs(inv_b, inst.qty_dp), "inventory_after": fs(inv_a, inst.qty_dp)},
            "order_id": f.order_id, "user": alias, "symbol": f.symbol, "side": f.side, "flagged": bool(f.flagged),
            "flag_note": f.flag_note, "run_id": f.run_id, "t_ms": f.hist_ts_ms}


def trade_public(s: Session, f: Fill) -> dict:
    """Trader-safe: no AI inventory, predictions or profit."""
    inst = INSTRUMENTS[f.symbol]
    fl = f.fields_json or {}
    posted = fl.get("posted", {"bids": [], "asks": []})
    quote = {"version": f.quote_version, "symbol": f.symbol, "valid_until_ms": f.created_ms,
             "mid": fs(d(fl.get("mid", f.mid_at_fill)), inst.price_dp),
             "bids": [{"price": fs(d(p), inst.price_dp), "size": fs(d(z), inst.qty_dp)} for p, z in posted["bids"]],
             "asks": [{"price": fs(d(p), inst.price_dp), "size": fs(d(z), inst.qty_dp)} for p, z in posted["asks"]],
             "mode": fl.get("quote_mode", "rule"), "halted": False}
    verb = "bought" if f.side == "BUY" else "sold"
    total = f.qty * f.price
    text = (f"You {verb} {fs(f.qty, inst.qty_dp)} {f.symbol} at {fs(f.price, inst.price_dp)} "
            f"(price level {f.level}). Value {fs(total, 2)} VUSD, fee {fs(f.fee, 2)} VUSD.")
    return {"fill_id": f.id, "order_id": f.order_id, "symbol": f.symbol, "side": f.side,
            "qty": fs(f.qty, inst.qty_dp), "price": fs(f.price, inst.price_dp), "fee": fs(f.fee, 2),
            "t_ms": f.display_ts_ms, "quote_seen": quote, "plain_text": text}


def rejected_detail(s: Session, o) -> dict:
    """Admin view of an order that risk checks rejected (nothing was traded). FACT/RULE only."""
    inst = INSTRUMENTS[o.symbol]
    from ..models import OrderEvent
    ev = s.execute(select(OrderEvent).where(OrderEvent.order_id == o.id).order_by(OrderEvent.id)).scalars().all()
    lines = [f"{o.type} {o.side} {fs(o.qty, inst.qty_dp)} {o.symbol}" +
             (f" limit {fs(o.limit_price, inst.price_dp)}" if o.limit_price is not None else "") +
             f", tolerance {fs(o.tolerance_bp, 2)} bp, quote version seen {o.quote_version_seen}"]
    return {"fill_id": f"order:{o.id}", "kind": "rejected_order", "order_id": o.id,
            "headline": f"Order from user U-{o.user_id} REJECTED ({o.reason_code}): no trade happened",
            "sections": [
                {"kind": "FACT", "title": "Order", "lines": lines},
                {"kind": "RULE", "title": "Why it was rejected", "lines": [f"{o.reason_code}: {o.reason_text}"]},
                {"kind": "FACT", "title": "Order timeline", "lines": [f"{e.event}: {e.detail}" for e in ev] or ["none"]}],
            "mark_outs": {"10s": None, "1m": None, "5m": None}, "quote_version": o.quote_version_seen or 0,
            "model_version": None,
            "balances": {"cash_before": "0.00", "cash_after": "0.00", "inventory_before": "0", "inventory_after": "0"},
            "user": f"U-{o.user_id}", "symbol": o.symbol, "side": o.side, "flagged": False, "flag_note": None,
            "run_id": o.run_id, "t_ms": o.replay_ts_ms or o.created_ms}

"""Trader-safe serializers. Nothing here may expose AI inventory, predictions or profit."""
from __future__ import annotations

from decimal import Decimal

from ..instruments import INSTRUMENTS
from ..money import ZERO, d, fs


def quote_dict(rec, inst) -> dict | None:
    if rec is None:
        return None
    zero = fs(ZERO, inst.qty_dp)
    return {"version": rec.version, "symbol": rec.symbol, "valid_until_ms": rec.valid_until,
            "mid": fs(rec.mid), "bids": [{"price": fs(lv.price, inst.price_dp), "size": fs(lv.remaining, inst.qty_dp)}
                                         for lv in rec.bids],
            "asks": [{"price": fs(lv.price, inst.price_dp), "size": fs(lv.remaining, inst.qty_dp)} for lv in rec.asks],
            "mode": rec.mode, "halted": rec.halted}


def instrument_dict(eng, sym: str) -> dict:
    inst = INSTRUMENTS[sym]
    ms = eng.market_status()
    rec = eng.sym[sym].live
    status = "open" if ms == "open" and rec is not None and not rec.halted else ("paused" if ms == "paused" else "halted")
    if ms == "open" and (rec is None or rec.halted):
        status = "halted"
    return {"symbol": sym, "name": inst.name, "kind": "crypto", "tick": fs(inst.tick), "lot": fs(inst.lot),
            "price_dp": inst.price_dp, "qty_dp": inst.qty_dp, "max_order_qty": fs(eng.L("max_order_qty", sym)),
            "min_notional": fs(inst.min_notional), "status": status,
            "data_available": sym in eng.sess.data}


def market_snapshot(eng, sym: str) -> dict:
    inst = INSTRUMENTS[sym]
    sess, i = eng.sess, eng.es["idx"]
    st = eng.store.stats(sess, sym, i) if sym in sess.data else None
    ltp = eng.store.ltp(sess, sym, i)
    rec = eng.sym[sym].live
    data = {"feed": eng.clock_dict()["feed"], "market_ts_ms": eng.hist_ts() or None,
            "data_source": eng.store.source_label}
    row = eng.store.row(sess, sym, i)
    if row and eng.feed_ok():
        sd = sess.data[sym]
        data.update(spread=fs(d(row[1])-d(row[0]), inst.price_dp), volatility_bp=float(sd.feats[i,6]))
        if sd.levels:
            for side, price, qty in (("bid",row[0],row[2]), ("ask",row[1],row[3])):
                data[side+"s"] = [{"price": fs(d(float(p)),inst.price_dp), "size": fs(d(float(q)),inst.qty_dp)}
                    for p,q in [(price,qty)] + [(sd.levels[f"{side}_px{k}"][i],
                                                sd.levels[f"{side}_qty{k}"][i]) for k in range(2,6)]]
    dp = inst.price_dp
    quote = quote_dict(rec, inst)
    if not eng.feed_ok() or not row:
        quote.update(halted=True, bids=[], asks=[])
        if not row:
            quote["mid"] = None
    if st is None or ltp is None:
        return {**data, "symbol": sym, "ltp": None, "prev_close": None, "change": "0.00", "change_pct": "0.00",
                "day_high": None, "day_low": None, "volume": "0", "quote": quote,
                "as_of_seq": eng.es["seq"]}
    ltp_d, pc = d(repr(ltp)), d(repr(st["prev_close"]))
    chg = ltp_d - pc
    pct = (chg / pc * 100) if pc else ZERO
    return {**data, "symbol": sym, "ltp": fs(ltp_d, dp), "prev_close": fs(pc, dp), "change": fs(chg, dp),
            "change_pct": fs(pct, 2), "day_high": fs(d(repr(st["day_high"])), dp), "day_low": fs(d(repr(st["day_low"])), dp),
            "volume": fs(d(repr(round(st["volume"], 6))), inst.qty_dp), "quote": quote,
            "as_of_seq": eng.es["seq"]}

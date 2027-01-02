"""Write session boundaries, compact health and decisions with the writer transaction."""
from uuid import uuid4

from ..db import now_ms
from ..instruments import INSTRUMENTS
from ..models import MarketDataSession, MarketDataHealth, ModelPrediction


def close(s, engine):
    if engine.feed_id:
        session = s.get(MarketDataSession, engine.feed_id)
        session.end_ms, session.status = now_ms(), "closed"


def begin(s, engine):
    if not engine.feed_id:
        # Single writer. Previous unclosed sessions indicate an interrupted process.
        from sqlalchemy import update
        s.execute(update(MarketDataSession).where(MarketDataSession.end_ms.is_(None))
                  .values(end_ms=now_ms(), status="interrupted"))
    close(s, engine)
    engine.feed_id = uuid4().hex
    store = engine.store
    symbols = ",".join(store.venues.values()) if store.streaming else ",".join(INSTRUMENTS[x].venue_symbol for x in engine.sess.data)
    session = MarketDataSession(id=engine.feed_id, start_ms=now_ms(), symbol=symbols,
                                source=store.source_label, mode=store.health()["mode"], status="starting")
    s.add(session)
    s.flush()
    health(s, engine)


def health(s, engine):
    h = engine.clock_dict()["feed"]
    session = s.get(MarketDataSession, engine.feed_id)
    session.status = h["status"]
    s.merge(MarketDataHealth(session_id=session.id, symbol=session.symbol, updated_ms=now_ms(),
                             age_ms=h.get("age_ms", engine.meters["data_age_ms"]), gaps=h["gaps"],
                             reconnects=h["reconnects"], healthy=h["healthy"], details=h))


def decision(s, engine, rec):
    model = rec.model_info
    s.add(ModelPrediction(session_id=engine.feed_id, symbol=rec.symbol, ts_ms=rec.hist_ts,
                          version=model["requested_version"], schema_hash=model.get("schema_hash"),
                          latency_ms=model["latency_ms"], fallback=rec.mode == "fallback",
                          prediction=dict(model=model, signals=rec.signals, action=rec.raw,
                                          adjustments=rec.adjustments, market=rec.market,
                                          bids=[[str(v.price), str(v.size)] for v in rec.bids],
                                          asks=[[str(v.price), str(v.size)] for v in rec.asks])))

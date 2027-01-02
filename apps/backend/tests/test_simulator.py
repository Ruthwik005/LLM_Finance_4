import asyncio
import json
import os
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import select

from dealer import db
from dealer.api.serializers import market_snapshot
from dealer.config import settings
from dealer.engine import ledger, telemetry
from dealer.engine.core import Engine
from dealer.errors import ApiError
from dealer.main import app
from dealer.market.live import Aggregator, BybitLiveMarketDataProvider, BOOK, TRADES
from dealer.market.store import ReplayStore
from dealer.models import MarketDataSession, ModelPrediction
from dealer.security import hash_password
from test_feed import event
from ai_models.quoteo_train import gen_day, backend_frames
from ai_models.walk_forward import folds
from ai_models.quoteo_train import date_range


class Simulator(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        old = db.engine
        db.engine = db._make_engine(f"sqlite:///{self.root}/test.db")
        db.SessionLocal.configure(bind=db.engine)
        ledger.clear_cache()

        def restore():
            db.engine.dispose()
            db.engine = old
            db.SessionLocal.configure(bind=old)
            ledger.clear_cache()
        self.addCleanup(restore)

    def replay(self):
        df, _ = gen_day("2023-06-01", 27000, 1.1, .1, 1)
        b, _ = backend_frames(df, None)
        b.to_parquet(self.root / "BTC_2023-06-01.parquet")
        (self.root / "manifest.json").write_text(json.dumps({"synthetic": True}))
        return ReplayStore(self.root)

    def engine(self, provider):
        e = Engine(provider)
        self.addCleanup(e.holder.pool.shutdown)
        e.bootstrap()
        e.run_cmd(telemetry.begin, e)
        e.run_cmd(e.cmd_create_user, "u@example.com", "User", hash_password("UserPass123!"), "trader")
        return e

    def trade(self, e):
        rec = e.sym["BTC"].live
        self.assertFalse(rec.halted)
        self.assertTrue(rec.asks)
        body = dict(symbol="BTC", side="BUY", type="MARKET", qty=Decimal("1.1"), quote_version=rec.version)
        order = e.run_cmd(e.cmd_place_order, 1, body, "test-key", "hash")
        self.assertEqual(order["status"], "partly_filled", order)
        self.assertEqual(len(order["fills"]), 2)
        self.assertEqual(e.run_cmd(e.cmd_place_order, 1, body, "test-key", "hash"), order)
        with self.assertRaises(ApiError):
            e.run_cmd(e.cmd_place_order, 1, body, "test-key", "different")
        with db.SessionLocal() as s:
            self.assertTrue(ledger.reconcile(s)["ok"])
            self.assertLess(abs(e.unexplained(s)), Decimal("0.00001"))
            self.assertIsNotNone(s.scalar(select(ModelPrediction)))
        snap = market_snapshot(e, "BTC")
        self.assertEqual(len(snap["bids"]), 5)
        self.assertNotIn("inventory_norm", str(snap))

    async def test_replay(self):
        e = self.engine(self.replay())
        await e.advance()
        self.trade(e)
        for action, speed in (("pause", None), ("speed", 5), ("play", None), ("restart", None)):
            e.run_cmd(e.cmd_replay, "admin", action, speed)
        self.assertEqual(e.es["idx"], e.store.preroll)
        e.run_cmd(e.cmd_kill, "admin", "test")
        self.assertFalse(e.sym["BTC"].live.bids)
        with self.assertRaises(ApiError):
            e._gate("BTC")

    async def test_live(self):
        p = BybitLiveMarketDataProvider()
        e = self.engine(p)
        self.assertFalse(e.feed_ok())
        t = db.now_ms()//500*500 - 1000
        a = Aggregator()
        a.push(event(t))
        a.push(event(t+400,2))
        a.push(event(t+600,3))
        p.exchange = p.received = t+1000
        p.ready.extend(a.push(event(t+1000,4)))
        await e.advance()
        p.ready.extend(a.push(event(t+1200,5)))
        await e.advance()
        self.trade(e)
        p.received -= 3000
        with self.assertRaises(ApiError):
            e._gate("BTC")
        await e.advance()
        self.assertTrue(e.sym["BTC"].live.halted)
        p.invalidate("disconnected")
        self.assertFalse(p.health()["healthy"])

    async def test_three_live_books(self):
        from dealer.market.provider import provider
        p = provider("live")
        e = self.engine(p)
        t = db.now_ms()//500*500 - 500
        messages = [{"op":"subscribe","success":True}]
        for u, offset in enumerate((0, 300, 700), 1):
            for sym, price in (("BTC",30000), ("ETH",2000), ("SOL",100)):
                msg = event(t+offset, u)
                msg["topic"] = BOOK.replace("BTC", sym)
                msg["data"]["s"] = sym+"USDT"
                if u == 1:
                    for side in ("a", "b"):
                        for level in msg["data"][side]:
                            level[0] = str(int(level[0])-30000+price)
                messages.append(msg)
        class Socket:
            async def send(self, raw):
                self.args = json.loads(raw)["args"]
            async def recv(self):
                if not messages:
                    raise EOFError
                return json.dumps(messages.pop(0))
        ws = Socket()
        with patch("dealer.market.live.now_ms", return_value=t+700), self.assertRaises(EOFError):
            await p.consume(ws)
        self.assertEqual(len(ws.args), 6)
        await e.advance()
        for sym, price in (("BTC",30000), ("ETH",2000), ("SOL",100)):
            self.assertEqual(float(market_snapshot(e, sym)["bids"][0]["price"]), price)
            self.assertEqual(p.candles(e.sess, sym, 0, 0, 5, 10)[0]["c"], price+.5)

    async def test_reconnect_and_shutdown(self):
        p = BybitLiveMarketDataProvider()
        t = db.now_ms()//500*500
        class Socket:
            async def __aenter__(self):
                self.messages = iter([{"op":"subscribe","success":True}, event(t), event(t+1, 3)])
                return self
            async def __aexit__(self, *args):
                return False
            async def send(self, msg):
                pass
            async def recv(self):
                return json.dumps(next(self.messages))
        with patch("dealer.market.live.websockets.connect", return_value=Socket()), patch("dealer.market.live.feed.retry", .01):
            p.start()
            for _ in range(100):
                await asyncio.sleep(.01)
                if p.gaps >= 2:
                    break
            await p.stop()
        self.assertGreaterEqual(p.gaps, 2)
        self.assertGreaterEqual(p.reconnects, 1)
        self.assertTrue(p.task.done())
        self.assertFalse(p.ready)

    async def test_invalidated_during_inference(self):
        p = BybitLiveMarketDataProvider()
        e = self.engine(p)
        t = db.now_ms()//500*500 - 1000
        p.received = p.exchange = t+1000
        a = Aggregator()
        a.push(event(t))
        a.push(event(t+300, 2))
        p.ready.extend(a.push(event(t+800, 3)))
        await e.advance()
        self.assertFalse(e.sym["BTC"].live.halted)
        p.ready.extend(a.push(event(t+1200, 4)))
        async def disconnect():
            p.invalidate("lost")
            return {}
        with patch.object(e, "_gather_model", disconnect):
            await e.advance()
        self.assertTrue(e.sym["BTC"].live.halted)
        self.assertFalse(e.sym["BTC"].live.asks)

    async def test_inventory_limit_and_fallback(self):
        e = self.engine(self.replay())
        e.es["quoter_mode"] = "model"
        await e.advance()
        self.assertEqual(e.sym["BTC"].live.mode, "fallback")
        self.assertGreater(e.fallback_count, 0)
        e.run_cmd(e.cmd_set_limits, "admin", {"max_inventory":{"BTC":str(e._house_qty("BTC"))}}, "test")
        self.assertFalse(e.sym["BTC"].live.bids)

    async def test_socket(self):
        p = BybitLiveMarketDataProvider()
        t = db.now_ms()//500*500
        messages = [event(t-500), {"op":"subscribe","success":True},
                    event(t,2), event(t+200,4)]
        class Socket:
            async def send(self, raw):
                self.sub = json.loads(raw)
            async def recv(self):
                return json.dumps(messages.pop(0))
        ws = Socket()
        with self.assertRaises(ValueError):
            await p.consume(ws)
        self.assertEqual(ws.sub["args"], [BOOK, TRADES])
        self.assertFalse(p.health()["healthy"])

    @unittest.skipUnless(os.getenv("TEST_MODEL"), "set TEST_MODEL to an exported model directory")
    async def test_export(self):
        path = Path(os.environ["TEST_MODEL"])
        for provider in [self.replay(), BybitLiveMarketDataProvider()]:
            e = Engine(provider)
            e.bootstrap()
            self.addCleanup(e.holder.pool.shutdown)
            e.run_cmd(telemetry.begin, e)
            if not provider.streaming:
                e.run_cmd(e.cmd_create_user, "u@example.com", "User", hash_password("UserPass123!"), "trader")
            with patch.object(settings, "models_dir", path.parent):
                ok, msg = e.holder.load(path.name)
                self.assertTrue(ok, msg)
                e.es["quoter_mode"] = "model"
                if provider.streaming:
                    t = db.now_ms()//500*500
                    agg = Aggregator()
                    agg.push(event(t-750000))
                    for i in range(1,1502):
                        for obs in agg.push(event(t-750000+i*500, i+1)):
                            provider.history.append(obs)
                    provider.ready.append(provider.history.pop())
                    provider.received = provider.exchange = t
                    e.await_open = False
                await e.advance()
                self.assertEqual(e.sym["BTC"].live.mode, "model", e.sym["BTC"].live.model_info)

                rec = e.sym["BTC"].live
                body = dict(symbol="BTC", side="BUY", type="MARKET", qty=Decimal("0.01"), quote_version=rec.version)
                order = e.run_cmd(e.cmd_place_order, 1, body, str(provider.streaming), "hash")
                self.assertTrue(order["fills"])
                self.assertEqual(len(market_snapshot(e, "BTC")["asks"]), 5)
                with db.SessionLocal() as s:
                    self.assertTrue(ledger.reconcile(s)["ok"])
                    self.assertLess(abs(e.unexplained(s)), Decimal("0.00001"))

    def test_api(self):
        store = self.replay()
        with patch("dealer.main.provider", return_value=store), TestClient(app) as c:
            e = app.state.engine
            for role in ["trader", "admin"]:
                email = role+"@example.com"
                c.portal.call(e.call, e.cmd_create_user, email, role, hash_password("TestPass123!"), role)
                auth = c.post("/api/auth/login", json=dict(email=email,password="TestPass123!")).json()
                headers = {"X-CSRF-Token": auth["csrf_token"]}
                self.assertEqual(c.get("/api/admin/predictions").status_code, 403 if role=="trader" else 200)
                self.assertEqual(c.post("/api/admin/source?mode=live").status_code,403)
                if role == "trader":
                    self.assertIn("realised_before_fees", c.get("/api/holdings").json())
                    with c.websocket_connect("/api/ws/market?symbols=BTC") as ws:
                        self.assertEqual(ws.receive_json()["data"]["feed"]["mode"], "demo")
                        ws.receive_json()
                        self.assertEqual(len(ws.receive_json()["data"]["asks"]), 5)
                else:
                    with patch.object(BybitLiveMarketDataProvider, "start"):
                        self.assertEqual(c.post("/api/admin/source?mode=live", headers=headers).status_code,200)
                    self.assertEqual(c.get("/api/readyz").status_code,503)
                    self.assertFalse(c.get("/api/market/BTC").json()["quote"]["bids"])
        with db.SessionLocal() as s:
            self.assertTrue(all(x.end_ms for x in s.scalars(select(MarketDataSession))))

    def test_folds(self):
        plan = list(folds(date_range("2023-06-01","2023-07-31")))
        for f in plan:
            self.assertLess(max(f["train"]), min(f["val"]))
            self.assertLess(max(f["val"]), min(f["test"]))
        self.assertFalse(set(plan[-1]["test"]) & set(plan[-2]["test"]))

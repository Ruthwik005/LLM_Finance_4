import unittest

import numpy as np

from dealer.market.live import Aggregator, BOOK, TRADES, SequenceGap
from dealer.market.store import _build_sym
from ai_models.quoteo_train import backend_frames, compute_features, gen_day
from ai_models.serving.quoter import ModelQuoter


def event(ts, u=1, bids=None, asks=None):
    if u == 1:
        bids = [[str(30000-10*i), "1"] for i in range(6)]
        asks = [[str(30001+10*i), "2"] for i in range(6)]
    return dict(topic=BOOK, type="snapshot" if u == 1 else "delta", ts=ts,
                data=dict(s="BTCUSDT", b=bids or [], a=asks or [], u=u, seq=u*10))


class FeedTests(unittest.TestCase):
    def test_buckets(self):
        a = Aggregator()
        a.push(event(1000))
        a.push(event(1400, 2, [["30000", "0"]]))
        a.push(dict(topic=TRADES, type="snapshot", ts=1501, data=[
            dict(s="BTCUSDT", T=t, p="30001", v="0.2", S="Buy", i=str(t)) for t in [1500,1501]]))
        (r, trades), = a.push(event(1700, 3))
        self.assertEqual((r["bid_px"], r["bid_px5"], r["ts_ms"], r["trade_n"]), (29990,29950,1500,1))
        self.assertEqual(r["ofi_l1"], -1)
        self.assertEqual(trades[0][0], 1500)
        self.assertEqual(a.push(event(2200, 4))[0][0]["trade_buy_vol"], .2)

    def test_gap(self):
        a = Aggregator()
        a.push(event(1000))
        with self.assertRaises(SequenceGap):
            a.push(event(1100, 3))
        a.push(event(1200))
        with self.assertRaises(ValueError):
            a.push(event(1500, 2, [["30002", "4"]]))

    def test_parity(self):
        df, _ = gen_day("2023-06-01", 27000, .25, .1, 1)
        b, _ = backend_frames(df, None)
        sd = _build_sym(b, None, int(b.ts_ms.iloc[0]), len(b))
        np.testing.assert_equal(sd.xfeat[1200:], compute_features(df,1200)[0][1200:])
        q = ModelQuoter.__new__(ModelQuoter)
        q.L = 64
        state = dict(feature_names=sd.xnames, window=sd.xfeat[-64:], window_ts_ms=b.ts_ms.values[-64:],
                     ts_ms=int(b.ts_ms.iloc[-1]))
        self.assertEqual(q._window(state).shape, (64,45))
        for bad in [dict(feature_names=sd.xnames[::-1]), dict(window=[]), dict(ts_ms=0),
                    dict(window=np.full((64,45),np.nan)), dict(window=np.full((64,45),np.inf))]:
            with self.assertRaises(ValueError):
                q._window({**state, **bad})

    def test_news_and_future_exclusion(self):
        from dealer.engine.newsfeat import step_features
        from ai_models.quoteo_train import news_step_features
        scores = np.array([.3, -.5])
        publications = np.array([1000, 3000])
        times = np.array([60999, 61000, 62999, 64000])
        trained = news_step_features(times, publications + 60000, scores)
        for now, expected in zip(times, trained):
            actual = step_features(now, list(zip(publications, scores)))
            np.testing.assert_allclose(list(actual.values()), expected, atol=1e-6)

    def test_missing_and_out_of_order(self):
        df, _ = gen_day("2023-06-01", 27000, .25, .1, 1)
        b, _ = backend_frames(df, None)
        start = int(b.ts_ms.iloc[0])
        sd = _build_sym(b.drop(columns=["ofi_l1"]), None, start, len(b))
        self.assertIn("ofi_l1", sd.degraded)
        with self.assertRaises(ValueError):
            _build_sym(b.iloc[::-1], None, start, len(b))
        b.loc[1300, "gap_flag"] = True
        sd = _build_sym(b, None, start, len(b))
        self.assertTrue(np.isnan(sd.xfeat[1300:]).all())

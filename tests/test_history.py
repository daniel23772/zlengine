"""Tests for history import decoding, resampling, requirements and the per-pair history window."""
from __future__ import annotations

import copy
import os
import sys
import tempfile
import unittest
from datetime import date

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zlengine import config as cfgmod  # noqa: E402
from zlengine import history as hist  # noqa: E402
from zlengine import pipeline, storage  # noqa: E402


class HistoryDecodeTest(unittest.TestCase):
    def test_decode_delta_encoded_candles(self):
        payload = {
            "timestamp": 1622678400000, "shift": 60000, "multiplier": 1e-05,
            "open": 1.22094, "high": 1.22097, "low": 1.22093, "close": 1.22093,
            "times": [0, 1, 3],
            "opens": [0, 0, 5], "highs": [0, 3, 2], "lows": [0, -10, -3],
            "closes": [0, -3, 7], "volumes": [18.87, 25.19, 6.03],
        }
        rows = hist.decode(payload)
        self.assertEqual([r["epoch"] for r in rows], [1622678400, 1622678460, 1622678640])
        self.assertAlmostEqual(rows[0]["open"], 1.22094, places=5)
        self.assertAlmostEqual(rows[1]["close"], 1.22090, places=5)
        self.assertAlmostEqual(rows[2]["open"], 1.22099, places=5)
        self.assertAlmostEqual(rows[2]["high"], 1.22102, places=5)
        self.assertAlmostEqual(rows[2]["low"], 1.22080, places=5)
        self.assertAlmostEqual(rows[2]["close"], 1.22097, places=5)

    def test_decode_empty(self):
        self.assertEqual(hist.decode({"times": []}), [])

    def test_aggregate_m1_to_m15(self):
        base = 1622678400  # 2021-06-03 00:00 UTC, aligned to 15m
        rows = [{"epoch": base + i * 60, "open": 1.0 + i, "high": 2.0 + i, "low": 0.5 + i,
                 "close": 1.1 + i} for i in range(31)]
        out = hist.aggregate(rows, 60, 900)
        self.assertEqual([r["epoch"] for r in out], [base, base + 900, base + 1800])
        self.assertEqual(out[0]["open"], 1.0)
        self.assertEqual(out[0]["high"], 16.0)
        self.assertEqual(out[0]["low"], 0.5)
        self.assertEqual(out[0]["close"], 15.1)
        self.assertEqual(out[2]["open"], 31.0)
        self.assertEqual(out[2]["close"], 31.1)

    def test_buckets_and_urls(self):
        self.assertEqual(hist.base_kind(60), "minute")
        self.assertEqual(hist.base_kind(900), "minute")
        self.assertEqual(hist.base_kind(3600), "hour")
        self.assertEqual(hist.base_kind(14400), "hour")
        self.assertEqual(hist.base_kind(86400), "day")
        days = hist.buckets("minute", date(2026, 12, 28), date(2026, 12, 30))
        self.assertEqual([k for k, _ in days], ["minute:2026-12-28", "minute:2026-12-29", "minute:2026-12-30"])
        # hour and day buckets stop before the current (incomplete) month or year
        months = hist.buckets("hour", date(2025, 11, 15), date(2026, 2, 3))
        self.assertEqual([k for k, _ in months], ["hour:2025-11", "hour:2025-12", "hour:2026-01"])
        months = hist.buckets("hour", date(2025, 11, 15), date(2026, 12, 29))
        self.assertEqual([k for k, _ in months][-2:], ["hour:2026-10", "hour:2026-11"])
        years = hist.buckets("day", date(2024, 6, 1), date(2026, 1, 5))
        self.assertEqual([k for k, _ in years], ["day:2024", "day:2025"])
        years = hist.buckets("day", date(2024, 6, 1), date(2026, 12, 29))
        self.assertEqual([k for k, _ in years], ["day:2024", "day:2025"])
        self.assertEqual(hist.bucket_url("XAU-USD", "minute:2021-06-03"),
                         "https://jetta.dukascopy.com/v1/candles/minute/XAU-USD/BID/2021/6/3")
        self.assertEqual(hist.bucket_url("BTC-USD", "hour:2021-06"),
                         "https://jetta.dukascopy.com/v1/candles/hour/BTC-USD/BID/2021/6")
        self.assertEqual(hist.bucket_url("EUR-USD", "day:2021"),
                         "https://jetta.dukascopy.com/v1/candles/day/EUR-USD/BID/2021")

    def test_requirements_use_pair_overrides(self):
        cfg = copy.deepcopy(cfgmod.DEFAULT_CONFIG)
        cfg["strategies"]["scalp"]["overrides"] = {"XAUUSD": {"history_years": 5}}
        cfg["strategies"]["long"]["overrides"] = {"BTCUSD": {"exec_tf": 3600, "htf_tf": 14400, "history_years": 2}}
        req = hist.requirements(cfg)
        # scalp: XAUUSD wins over BTCUSD/EURUSD on 1m and 15m
        self.assertEqual(req[("XAUUSD", 60)], 5)
        self.assertEqual(req[("XAUUSD", 900)], 5)
        self.assertEqual(req[("BTCUSD", 60)], 1)
        # long: BTCUSD has its own timeframes and 2 years; the others keep 4H/1D with 5 years
        # intermediate also uses BTCUSD 1H with 3 years, so 3 wins over 2
        self.assertEqual(req[("BTCUSD", 3600)], 3)
        self.assertEqual(req[("BTCUSD", 14400)], 2)
        self.assertEqual(req[("XAUUSD", 14400)], 5)
        self.assertEqual(req[("XAUUSD", 86400)], 5)
        # "0" disables a pair
        cfg["strategies"]["scalp"]["overrides"]["EURUSD"] = {"history_years": 0}
        self.assertNotIn(("EURUSD", 60), hist.requirements(cfg))


class HistoryWindowTest(unittest.TestCase):
    def test_build_frame_for_limits_rows_to_history_years(self):
        conn = storage.open_db(":memory:")
        n_exec, n_htf = 3000, 800
        last = 1_760_000_000 // 3600 * 3600
        exec_tf, htf_tf = 3600, 14400
        rng = np.random.default_rng(3)
        exec_start = last - (n_exec - 1) * exec_tf
        htf_start = last - (n_htf - 1) * htf_tf

        def mk(n, start, tf):
            closes = 100 + np.cumsum(rng.normal(0, 0.2, n))
            rows = [{"epoch": int(start + i * tf), "open": float(closes[i]), "high": float(closes[i] + 0.5),
                     "low": float(closes[i] - 0.5), "close": float(closes[i] + 0.1)} for i in range(n)]
            return rows

        storage.upsert_candles(conn, "XAUUSD", exec_tf, mk(n_exec, exec_start, exec_tf), source="dukascopy")
        storage.upsert_candles(conn, "XAUUSD", htf_tf, mk(n_htf, htf_start, htf_tf), source="dukascopy")

        cfg = copy.deepcopy(cfgmod.DEFAULT_CONFIG)
        cfg["strategies"]["long"]["exec_tf"] = exec_tf
        cfg["strategies"]["long"]["htf_tf"] = htf_tf
        cfg["strategies"]["long"]["history_years"] = 0.25   # about 91 days
        cfg["strategies"]["long"]["length"] = 20
        one = pipeline.build_frame_for(conn, cfg, "long", "XAUUSD", log=lambda *a: None)
        self.assertIsNotNone(one)
        cutoff = int(last - 0.25 * cfgmod.SECONDS_PER_YEAR)
        self.assertGreaterEqual(int(one["epoch"].min()), cutoff)
        self.assertEqual(int(one["epoch"].max()), int(last))
        self.assertEqual(len(one), (last - cutoff) // exec_tf + 1)

        cfg["strategies"]["long"]["overrides"] = {"XAUUSD": {"history_years": 0.5}}
        two = pipeline.build_frame_for(conn, cfg, "long", "XAUUSD", log=lambda *a: None)
        self.assertGreater(len(two), len(one))
        # the warm-up slice must not change features inside the window
        common = set(one["epoch"]) & set(two["epoch"])
        a = one.set_index("epoch").loc[sorted(common)]
        b = two.set_index("epoch").loc[sorted(common)]
        cols = ["trend", "zlema", "atr", "htf_trend", "dist_zlema_atr"]
        # The EMA seed differs with the warm-up slice, so a longer warm-up leaves
        # only tiny numeric differences inside the shared window.
        np.testing.assert_allclose(a[cols].to_numpy(dtype=float), b[cols].to_numpy(dtype=float),
                                   atol=1e-6, rtol=1e-5)

    def test_history_fetch_markers(self):
        conn = storage.open_db(":memory:")
        self.assertEqual(storage.history_done(conn, "XAUUSD", "dukascopy", 60), set())
        storage.mark_history_fetch(conn, "XAUUSD", "dukascopy", "minute:2021-06-03", 60, 1416)
        storage.mark_history_fetch(conn, "XAUUSD", "dukascopy", "minute:2021-06-04", 60, 0)
        storage.mark_history_fetch(conn, "XAUUSD", "dukascopy", "minute:2021-06-03", 900, 100)
        self.assertEqual(storage.history_done(conn, "XAUUSD", "dukascopy", 60),
                         {"minute:2021-06-03", "minute:2021-06-04"})
        self.assertEqual(storage.history_done(conn, "XAUUSD", "dukascopy", 900), {"minute:2021-06-03"})
        self.assertEqual(storage.history_done(conn, "BTCUSD", "dukascopy", 60), set())


if __name__ == "__main__":
    unittest.main()

"""Tests for the Zero Lag port, no-lookahead features, labels, evaluation and training."""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zlengine import model as mdl  # noqa: E402
from zlengine.evaluation import early_signal_report, signal_outcome  # noqa: E402
from zlengine.features import FEATURES, build_frame  # noqa: E402
from zlengine.indicators import _ema, align_htf, warmup_bars, zero_lag  # noqa: E402


# --------------------------------------------------------------------------- helpers

def make_ohlc(n: int, seed: int = 7, start: float = 100.0, vol: float = 0.004) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0, vol, n) + 0.0006 * np.sin(np.arange(n) / 23.0)
    close = start * np.exp(np.cumsum(returns))
    open_ = np.concatenate(([start], close[:-1]))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    epoch = 1_700_000_000 + np.arange(n) * 900
    return pd.DataFrame({"epoch": epoch, "open": open_, "high": high, "low": low, "close": close})


def reference_pine(df: pd.DataFrame, length: int, mult: float) -> dict:
    """Independent, literal transcription of the Pine Script (different code path)."""
    close = [float(x) for x in df["close"]]
    high = [float(x) for x in df["high"]]
    low = [float(x) for x in df["low"]]
    n = len(close)
    lag = math.floor((length - 1) / 2)
    src = [float("nan")] * n
    for i in range(lag, n):
        src[i] = close[i] + (close[i] - close[i - lag])

    # ta.ema over non-na values with SMA seed
    vals = [v for v in src if not math.isnan(v)]
    ema_vals = [float("nan")] * len(vals)
    alpha = 2.0 / (length + 1)
    if len(vals) >= length:
        prev = sum(vals[:length]) / length
        ema_vals[length - 1] = prev
        for j in range(length, len(vals)):
            prev = alpha * vals[j] + (1 - alpha) * prev
            ema_vals[j] = prev
    zlema = [float("nan")] * lag + ema_vals
    zlema = (zlema + [float("nan")] * n)[:n]

    tr = [high[0] - low[0]]
    for i in range(1, n):
        tr.append(max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1])))
    atr = [float("nan")] * n
    if n >= length:
        prev = sum(tr[:length]) / length
        atr[length - 1] = prev
        for i in range(length, n):
            prev = (prev * (length - 1) + tr[i]) / length
            atr[i] = prev
    vol = [float("nan")] * n
    w = length * 3
    for i in range(w - 1, n):
        window = atr[i - w + 1: i + 1]
        if all(not math.isnan(x) for x in window):
            vol[i] = max(window) * mult

    trend = [0] * n
    for i in range(1, n):
        t = trend[i - 1]
        if not (math.isnan(zlema[i]) or math.isnan(zlema[i - 1]) or math.isnan(vol[i]) or math.isnan(vol[i - 1])):
            if close[i - 1] <= zlema[i - 1] + vol[i - 1] and close[i] > zlema[i] + vol[i]:
                t = 1
            if close[i - 1] >= zlema[i - 1] - vol[i - 1] and close[i] < zlema[i] - vol[i]:
                t = -1
        trend[i] = t
    entry_bull, entry_bear, bull_flip, bear_flip = [False] * n, [False] * n, [False] * n, [False] * n
    for i in range(1, n):
        if math.isnan(zlema[i]) or math.isnan(zlema[i - 1]):
            continue
        co = close[i - 1] <= zlema[i - 1] and close[i] > zlema[i]
        cu = close[i - 1] >= zlema[i - 1] and close[i] < zlema[i]
        entry_bull[i] = co and trend[i] == 1 and trend[i - 1] == 1
        entry_bear[i] = cu and trend[i] == -1 and trend[i - 1] == -1
        bull_flip[i] = trend[i - 1] <= 0 and trend[i] > 0
        bear_flip[i] = trend[i - 1] >= 0 and trend[i] < 0
    return {"zlema": zlema, "atr": atr, "volatility": vol, "trend": trend,
            "entry_bull": entry_bull, "entry_bear": entry_bear,
            "bull_flip": bull_flip, "bear_flip": bear_flip}


def assert_allclose_nan(tc, a, b, tol=1e-9):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    tc.assertTrue(np.array_equal(np.isnan(a), np.isnan(b)), "NaN positions differ")
    ok = ~np.isnan(a)
    tc.assertTrue(np.allclose(a[ok], b[ok], atol=tol, rtol=1e-9), "values differ")


# --------------------------------------------------------------------------- tests

class TestPinePrimitives(unittest.TestCase):
    def test_ema_ignores_leading_na_and_uses_sma_seed(self):
        out = _ema(np.array([np.nan, 1.0, 2.0, 3.0, 4.0]), 3)
        # first valid window = (1,2,3) -> seed 2.0 at original index 3; next = 0.5*4+0.5*2 = 3.0
        assert_allclose_nan(self, out, [np.nan, np.nan, np.nan, 2.0, 3.0])

    def test_lag_is_floor_half(self):
        self.assertEqual((70 - 1) // 2, 34)

    def test_constant_series_has_no_trend(self):
        n = 500
        df = pd.DataFrame({"open": [100.0] * n, "high": [101.0] * n, "low": [99.0] * n,
                           "close": [100.0] * n})
        ind = zero_lag(df, length=10, mult=1.2)
        self.assertTrue(np.all(ind["trend"].to_numpy() == 0))
        last = ind.iloc[-1]
        self.assertAlmostEqual(last["zlema"], 100.0)
        self.assertAlmostEqual(last["atr"], 2.0)
        self.assertAlmostEqual(last["volatility"], 2.4)


class TestZeroLagAgainstReference(unittest.TestCase):
    def test_random_walk_matches_reference(self):
        df = make_ohlc(900, seed=11)
        length, mult = 10, 1.2
        got = zero_lag(df, length=length, mult=mult)
        ref = reference_pine(df, length, mult)
        assert_allclose_nan(self, got["zlema"].to_numpy(), ref["zlema"])
        assert_allclose_nan(self, got["atr"].to_numpy(), ref["atr"])
        assert_allclose_nan(self, got["volatility"].to_numpy(), ref["volatility"])
        for k in ("trend", "bull_flip", "bear_flip", "entry_bull", "entry_bear"):
            self.assertTrue(np.array_equal(got[k].to_numpy().astype(bool), np.array(ref[k], dtype=bool)),
                            f"{k} differs from reference")
        self.assertGreaterEqual(int(got["bull_flip"].sum() + got["bear_flip"].sum()), 2, "test has no flips")

    def test_default_length_warmup(self):
        df = make_ohlc(1200, seed=3, vol=0.006)
        ind = zero_lag(df, length=70, mult=1.2)
        first_valid = int(np.flatnonzero(~np.isnan(ind["volatility"].to_numpy()))[0])
        self.assertEqual(first_valid, 69 + 209)  # (length-1) + (length*3 - 1)
        # trend can only change once both zlema and volatility exist
        self.assertTrue(np.all(ind["trend"].to_numpy()[: first_valid + 1] == 0))
        self.assertEqual(warmup_bars(70, 60, 60), 278 * 2)  # own warmup + HTF warmup

    def test_flip_logic_on_constructed_path(self):
        # flat bars, then a step up above the upper band, then a step down below the lower band
        n = 460
        close = np.full(n, 100.0)
        close[330:366] = 110.0
        close[366:] = 85.0
        high = close + 0.5
        low = close - 0.5
        df = pd.DataFrame({"open": close, "high": high, "low": low, "close": close})
        ind = zero_lag(df, length=20, mult=1.2)
        trend = ind["trend"].to_numpy()
        self.assertEqual(trend[329], 0)
        self.assertEqual(trend[330], 1)   # close 110 crosses above zlema + volatility
        self.assertEqual(trend[366], -1)  # close 85 falls below zlema - volatility
        first_bull = int(np.flatnonzero(ind["bull_flip"].to_numpy())[0])
        first_bear = int(np.flatnonzero(ind["bear_flip"].to_numpy())[0])
        self.assertLess(first_bull, first_bear)
        # entry arrows require an existing trend (trend[i-1] == trend[i])
        eb = ind["entry_bull"].to_numpy()
        self.assertTrue(np.all(trend[eb] == 1))
        self.assertTrue(np.all(trend[np.flatnonzero(eb) - 1] == 1))

    def test_align_htf_has_no_lookahead(self):
        exec_epoch = np.arange(0, 3600, 60) + 1_700_000_000
        htf_epoch = np.arange(0, 3600, 900) + 1_700_000_000
        vals = {"htf_trend": np.array([1, -1, 1, -1])}
        a = align_htf(exec_epoch, htf_epoch, 900, vals, 60)["htf_trend"]
        # before the first 15m bar closes the integer value is the neutral 0
        self.assertTrue(np.all(a[:14] == 0))
        # 15m bar 0 closes at exec bar 14's close time (open + 15m)
        self.assertEqual(a[14], 1)
        self.assertEqual(a[29], -1)
        # a value that changes later must not move earlier results
        vals2 = {"htf_trend": np.array([1, -1, 99, -1])}
        b = align_htf(exec_epoch, htf_epoch, 900, vals2, 60)["htf_trend"]
        self.assertTrue(np.array_equal(a[:30], b[:30], equal_nan=True))


class TestFeaturesAndLabels(unittest.TestCase):
    def setUp(self):
        self.exec_df = make_ohlc(900, seed=21)
        self.htf_df = make_ohlc(900, seed=22).copy()
        self.htf_df["epoch"] = 1_700_000_000 + np.arange(900) * 900
        self.strategy = {"exec_tf": 60, "htf_tf": 900, "length": 12, "mult": 1.2, "horizon": 8}

    def test_features_do_not_use_future_bars(self):
        full = build_frame(self.exec_df, self.htf_df, self.strategy, "XAUUSD")
        cut = 700
        ex2 = self.exec_df.iloc[:cut].copy()
        htf_cut = self.htf_df[self.htf_df["epoch"] + 900 <= ex2["epoch"].iloc[-1] + 60].copy()
        partial = build_frame(ex2, htf_cut, self.strategy, "XAUUSD")
        for col in FEATURES:
            a = full[col].to_numpy()[:cut]
            b = partial[col].to_numpy()
            assert_allclose_nan(self, b, a)
        self.assertTrue(all(c in full.columns for c in FEATURES))

    def test_labels_are_consistent(self):
        s = self.strategy
        feat = build_frame(self.exec_df, self.htf_df, s, "XAUUSD")
        n = len(feat)
        h = s["horizon"]
        # last h bars have no complete horizon
        self.assertTrue(feat["y_up"].iloc[-h:].isna().all())
        self.assertTrue(feat["mfe_up"].iloc[-h:].isna().all())
        bull = feat["bull_flip"].to_numpy()
        bars_to_up = feat["bars_to_up"].to_numpy()
        for i in range(n - h):
            want = any(bull[i + 1: i + 1 + h])
            if pd.notna(feat["y_up"].iloc[i]):
                self.assertEqual(bool(feat["y_up"].iloc[i]), want, f"row {i}")
        confirmed = [i for i in range(n - h) if bars_to_up[i] <= h]
        self.assertGreater(len(confirmed), 0)
        self.assertTrue((feat["mfe_up"].iloc[confirmed] >= 0).all())
        self.assertTrue((feat["mae_up"].iloc[confirmed] >= 0).all())


class TestEvaluationAndBacktest(unittest.TestCase):
    def setUp(self):
        self.strategy = {"exec_tf": 60, "htf_tf": 900, "length": 12, "mult": 1.2, "horizon": 8,
                         "entry_threshold": 0.55, "exhaust_threshold": 0.6}
        ex = make_ohlc(900, seed=31, vol=0.005)
        htf = make_ohlc(900, seed=32, vol=0.005)
        htf["epoch"] = 1_700_000_000 + np.arange(900) * 900
        self.feat = build_frame(ex, htf, self.strategy, "XAUUSD")
        rng = np.random.default_rng(5)
        n = len(self.feat)
        self.probs = pd.DataFrame({
            "prob_up_early": rng.uniform(0, 1, n), "prob_down_early": rng.uniform(0, 1, n),
            "prob_up_exhaust": rng.uniform(0, 1, n), "prob_down_exhaust": rng.uniform(0, 1, n),
        })

    def test_signal_outcome_matches_report(self):
        feat = self.feat
        h = self.strategy["horizon"]
        close = feat["close"].to_numpy()
        high = feat["high"].to_numpy()
        low = feat["low"].to_numpy()
        atr = feat["atr"].to_numpy()
        bf = feat["bull_flip"].to_numpy()
        sf = feat["bear_flip"].to_numpy()
        cand = [i for i in range(len(feat) - h) if feat["bars_to_up"].iloc[i] <= h and feat["atr"].iloc[i] > 0]
        self.assertGreater(len(cand), 0)
        i = cand[0]
        oc = signal_outcome(close, high, low, atr, bf, sf, i, "up", h)
        self.assertTrue(oc["confirmed"])
        self.assertEqual(oc["lead_bars"], int(feat["bars_to_up"].iloc[i]))
        self.assertAlmostEqual(oc["mfe_atr"], float(feat["mfe_up"].iloc[i]), places=3)
        self.assertAlmostEqual(oc["mae_atr"], float(feat["mae_up"].iloc[i]), places=3)
        self.assertAlmostEqual(oc["pnl_ml_atr"] - oc["pnl_zl_atr"], oc["improvement_atr"], places=3)

        rep = early_signal_report(feat, self.probs, self.strategy, thresholds=[0.0], start_epoch=0)
        s = rep["directions"]["up"]["thresholds"]["0.00"]
        want = [j for j in range(len(feat) - h)
                if feat["trend"].iloc[j] != 1 and feat["mfe_up"].iloc[j] == feat["mfe_up"].iloc[j]]
        self.assertEqual(s["n_signals"], len(want))
        hits = sum(1 for j in want if feat["bars_to_up"].iloc[j] <= h)
        self.assertAlmostEqual(s["hit_rate"], hits / len(want), places=4)

    def test_backtest_rules(self):
        from zlengine.backtest import run_symbol_backtest
        res = run_symbol_backtest(self.feat, self.probs, self.strategy, cost=0.05,
                                  start_epoch=int(self.feat["epoch"].iloc[400]))
        for key in ("baseline", "ml"):
            trades = res[key]["trades"]
            self.assertGreater(len(trades), 0)
            for t in trades:
                self.assertIn(t["reason"], ("flip", "stop", "exhaust", "end"))
                self.assertGreaterEqual(t["bars_held"], 0)
                self.assertTrue(np.isfinite(t["r_multiple"]))
            eq = res[key]["equity"]
            self.assertEqual(eq[0][1], 0.0)
            self.assertAlmostEqual(eq[-1][1], res[key]["metrics"]["total_r"], places=5)
        # baseline never carries an "exhaust" exit or an early entry
        self.assertTrue(all((not t["early"]) for t in res["baseline"]["trades"]))
        self.assertTrue(all(t["reason"] != "exhaust" for t in res["baseline"]["trades"]))
        # first baseline entry must be a flip/continuation with the HTF filter agreeing
        bt = res["baseline"]["trades"][0]
        rows = self.feat[self.feat["epoch"] == bt["entry_epoch"]]
        r = rows.iloc[0]
        self.assertTrue(bool(r["bull_flip"] or r["entry_bull"] or r["bear_flip"] or r["entry_bear"]))
        self.assertEqual(int(r["htf_trend"]), bt["side"])


class TestTraining(unittest.TestCase):
    def test_train_predict_roundtrip(self):
        frames = {}
        for sym, seed in (("XAUUSD", 41), ("BTCUSD", 42)):
            ex = make_ohlc(700, seed=seed, vol=0.005)
            htf = make_ohlc(700, seed=seed + 10, vol=0.006)
            htf["epoch"] = 1_700_000_000 + np.arange(700) * 900
            strat = {"exec_tf": 60, "htf_tf": 900, "length": 12, "mult": 1.2, "horizon": 8,
                     "entry_threshold": 0.55, "exhaust_threshold": 0.6}
            frames[sym] = build_frame(ex, htf, strat, sym)
        model_cfg = {"train_frac": 0.7, "val_frac": 0.15, "n_estimators": 40, "learning_rate": 0.1,
                     "num_leaves": 15, "min_child_samples": 20, "subsample": 0.9, "colsample": 0.9,
                     "reg_lambda": 1.0, "random_state": 1}
        strategy = {"exec_tf": 60, "htf_tf": 900, "length": 12, "mult": 1.2, "horizon": 8,
                    "entry_threshold": 0.55, "exhaust_threshold": 0.6}
        artifact, metrics, split, n_rows = mdl.train_strategy(frames, "test", strategy, model_cfg,
                                                              log=lambda m: None)
        self.assertGreater(n_rows, 500)
        self.assertLess(split["train_end"], split["val_end"])
        self.assertTrue(artifact["holdout"])
        self.assertTrue(artifact["final"])
        probs = mdl.predict(artifact, frames["XAUUSD"], "final")
        self.assertEqual(list(probs.columns), mdl.PROB_COLS)
        vals = probs.to_numpy()
        vals = vals[np.isfinite(vals)]
        self.assertTrue(np.all((vals >= 0) & (vals <= 1)))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.joblib")
            mdl.save_artifact(artifact, path)
            loaded = mdl.load_artifact(path)
            p2 = mdl.predict(loaded, frames["XAUUSD"].iloc[-5:], "final")
            self.assertTrue(np.allclose(probs.iloc[-5:].fillna(-1).to_numpy(),
                                        p2.fillna(-1).to_numpy()))


class TestConfigOverrides(unittest.TestCase):
    def setUp(self):
        import copy
        import json
        from zlengine import config as cfgmod
        self.cfgmod = cfgmod
        self.json = json
        self.cfg = copy.deepcopy(cfgmod.DEFAULT_CONFIG)
        self.cfg["strategies"]["scalp"]["symbols"] = ["XAUUSD", "BTCUSD"]

    def _set(self, symbol, **fields):
        self.cfg["strategies"]["scalp"]["overrides"][symbol] = fields

    def test_defaults_have_no_overrides(self):
        # scalp keeps clean defaults; intermediate carries per-pair overrides
        self.assertEqual(self.cfgmod.DEFAULT_CONFIG["strategies"]["scalp"]["overrides"], {})

    def test_override_wins_and_reset_follows_general(self):
        cfgm = self.cfgmod
        gen = cfgm.effective_strategy(self.cfg, "scalp", "XAUUSD")
        self.assertEqual(gen["entry_threshold"], self.cfg["strategies"]["scalp"]["entry_threshold"])
        self.assertFalse(cfgm.pair_is_custom(self.cfg, "scalp", "XAUUSD"))
        self._set("XAUUSD", entry_threshold=0.72)
        eff = cfgm.effective_strategy(self.cfg, "scalp", "XAUUSD")
        self.assertEqual(eff["entry_threshold"], 0.72)
        # the other pair and the general settings are not touched
        self.assertEqual(cfgm.effective_strategy(self.cfg, "scalp", "BTCUSD")["entry_threshold"],
                         gen["entry_threshold"])
        self.assertEqual(self.cfg["strategies"]["scalp"]["entry_threshold"], gen["entry_threshold"])
        # a general change does not leak into the custom pair
        self.cfg["strategies"]["scalp"]["entry_threshold"] = 0.66
        self.cfg["strategies"]["scalp"]["horizon"] = 9
        eff = cfgm.effective_strategy(self.cfg, "scalp", "XAUUSD")
        self.assertEqual(eff["entry_threshold"], 0.72)
        self.assertEqual(eff["horizon"], 9)   # not overridden -> follows general
        # reset: pair follows the general settings again
        self.cfg["strategies"]["scalp"]["overrides"] = {}
        eff = cfgm.effective_strategy(self.cfg, "scalp", "XAUUSD")
        self.assertEqual(eff["entry_threshold"], 0.66)
        self.assertEqual(eff["horizon"], 9)
        self.assertFalse(cfgm.pair_is_custom(self.cfg, "scalp", "XAUUSD"))

    def test_artifact_id_changes_only_on_structural_override(self):
        cfgm = self.cfgmod
        self.assertEqual(cfgm.artifact_id(self.cfg, "scalp", "XAUUSD"), "scalp")
        self._set("XAUUSD", entry_threshold=0.7, exhaust_threshold=0.8)
        self.assertEqual(cfgm.artifact_id(self.cfg, "scalp", "XAUUSD"), "scalp")
        self.assertEqual(cfgm.model_groups(self.cfg, "scalp"), {"scalp": ["XAUUSD", "BTCUSD"]})
        for key, val in (("length", 40), ("mult", 1.5), ("horizon", 10),
                         ("exec_tf", 1800), ("htf_tf", 14400)):
            self._set("XAUUSD", **{key: val})
            self.assertEqual(cfgm.artifact_id(self.cfg, "scalp", "XAUUSD"), "scalp__XAUUSD", key)
            self.assertEqual(cfgm.model_groups(self.cfg, "scalp"),
                             {"scalp__XAUUSD": ["XAUUSD"], "scalp": ["BTCUSD"]})
            self._set("XAUUSD", entry_threshold=0.7)
        # value equal to the general value is not a structural change
        self._set("XAUUSD", length=self.cfg["strategies"]["scalp"]["length"])
        self.assertEqual(cfgm.artifact_id(self.cfg, "scalp", "XAUUSD"), "scalp")

    def test_unknown_fields_are_ignored(self):
        cfgm = self.cfgmod
        self.cfg["strategies"]["scalp"]["overrides"]["XAUUSD"] = {"bogus": 1, "label": "x"}
        self.assertEqual(cfgm.pair_override(self.cfg["strategies"]["scalp"], "XAUUSD"), {})
        self.assertEqual(cfgm.artifact_id(self.cfg, "scalp", "XAUUSD"), "scalp")

    def test_api_override_validation(self):
        from fastapi import HTTPException
        from zlengine import api
        self.cfg["strategies"]["scalp"]["symbols"] = ["XAUUSD"]
        out = api._validate_overrides(self.cfg, "scalp", {"XAUUSD": {"entry_threshold": 0.7}})
        self.assertEqual(out, {"XAUUSD": {"entry_threshold": 0.7}})
        self.assertEqual(api._validate_overrides(self.cfg, "scalp", None), {})
        self.assertEqual(api._validate_overrides(self.cfg, "scalp", {"XAUUSD": {}}), {})
        for bad in ({"XAUUSD": {"bogus": 1}},
                    {"XAUUSD": {"entry_threshold": 1.5}},
                    {"XAUUSD": {"exec_tf": 3600, "htf_tf": 900}},
                    {"NOPE": {"entry_threshold": 0.7}}):
            with self.assertRaises(HTTPException):
                api._validate_overrides(self.cfg, "scalp", bad)


class TestPairOverridesPipeline(unittest.TestCase):
    """Train and backtest with one pair on its own settings, then reset it."""

    def test_train_and_backtest_with_override_then_reset(self):
        import copy
        from zlengine import config as cfgmod
        from zlengine import pipeline, storage
        old_dir = cfgmod.DATA_DIR
        with tempfile.TemporaryDirectory() as d:
            cfgmod.DATA_DIR = d
            try:
                conn = storage.open_db()
                ex = make_ohlc(700, seed=51, vol=0.004)
                htf = make_ohlc(700, seed=52, vol=0.005)
                htf["epoch"] = 1_700_000_000 + np.arange(700) * 900
                storage.upsert_candles(conn, "XAUUSD", 900, ex.to_dict("records"))
                storage.upsert_candles(conn, "XAUUSD", 3600, htf.to_dict("records"))
                # indicator states are kept per (length, mult)
                storage.save_indicator(conn, "XAUUSD", 900, ex, length=20, mult=1.2)
                self.assertEqual(len(storage.load_indicator(conn, "XAUUSD", 900, length=20, mult=1.2)), 700)
                self.assertEqual(len(storage.load_indicator(conn, "XAUUSD", 900, length=70, mult=1.2)), 0)
                cfg = copy.deepcopy(cfgmod.DEFAULT_CONFIG)
                cfg["strategies"]["scalp"].update({"symbols": ["XAUUSD"], "exec_tf": 900, "htf_tf": 3600})
                cfg["strategies"]["scalp"]["overrides"]["XAUUSD"] = {
                    "exec_tf": 900, "htf_tf": 3600, "length": 20, "horizon": 3,
                    "entry_threshold": 0.55, "exhaust_threshold": 0.6,
                }
                cfg["model"].update({"n_estimators": 25, "num_leaves": 7, "learning_rate": 0.1,
                                     "min_child_samples": 20})
                cfgmod.save_config(conn, cfg)
                silent = lambda m: None  # noqa: E731
                out = pipeline.train_all(conn, cfg, log=silent, only=["scalp"])
                self.assertIn("scalp__XAUUSD", out["scalp"])
                self.assertTrue(os.path.exists(os.path.join(d, "models", "scalp__XAUUSD.joblib")))
                self.assertFalse(os.path.exists(os.path.join(d, "models", "scalp.joblib")))
                bt = pipeline.backtest_all(conn, cfg, log=silent, only=["scalp"])
                sym_out = bt["scalp"]["symbols"]["XAUUSD"]
                self.assertEqual(sym_out["artifact_id"], "scalp__XAUUSD")
                saved = storage.latest_backtests(conn)[0]
                self.assertEqual(saved["artifact_id"], "scalp__XAUUSD")
                self.assertEqual(saved["results"]["effective"]["exec_tf"], 900)
                self.assertEqual(saved["results"]["overridden"],
                                 ["entry_threshold", "exec_tf", "exhaust_threshold", "horizon",
                                  "htf_tf", "length"])
                # reset to general: general model is trained, stale pair model is removed
                cfg["strategies"]["scalp"]["overrides"] = {}
                out = pipeline.train_all(conn, cfg, log=silent, only=["scalp"])
                self.assertIn("path", out["scalp"]["scalp"])
                self.assertTrue(os.path.exists(os.path.join(d, "models", "scalp.joblib")))
                self.assertFalse(os.path.exists(os.path.join(d, "models", "scalp__XAUUSD.joblib")))
                conn.close()
            finally:
                cfgmod.DATA_DIR = old_dir


class TestSignalAlerts(unittest.TestCase):
    def test_alert_feed_and_dedupe(self):
        from zlengine import alerts as al, config as cfgmod, storage
        from zlengine.forward import ForwardRunner

        old_dir = cfgmod.DATA_DIR
        with tempfile.TemporaryDirectory() as d:
            cfgmod.DATA_DIR = d
            try:
                conn = storage.open_db()
                for i in range(55):
                    storage.add_alert(conn, al.build_alert("early_up", "scalp", "XAUUSD", i, 100.0, 0.7, 0.6))
                feed = storage.get_alerts(conn, 30)
                self.assertEqual(len(feed), 30)
                self.assertGreater(feed[0]["id"], feed[-1]["id"])
                self.assertEqual(feed[0]["epoch"], 54)
                self.assertEqual(len(storage.get_alerts(conn, 50)), 50)

                cfg = cfgmod.DEFAULT_CONFIG
                runner = ForwardRunner(cfg, conn=conn, log=lambda m: None)
                for _ in range(2):   # same bar twice must alert once
                    runner._emit_alert("early_down", "scalp", "BTCUSD", 1700000000, 42000.0, 0.71, 0.60)
                got = [a for a in storage.get_alerts(conn, 50)
                       if a["config_id"] == "scalp" and a["symbol"] == "BTCUSD"]
                self.assertEqual(len(got), 1)
                self.assertEqual(got[0]["kind"], "early_down")
                self.assertIn("EARLY DOWN", al.text(got[0]))
                self.assertIn("p=0.710", al.text(got[0]))
                with self.assertRaises(ValueError):
                    al.push_alert("ftp://bad", got[0])
                conn.close()
            finally:
                cfgmod.DATA_DIR = old_dir

    def test_config_accepts_alerts_and_rejects_bad_url(self):
        from fastapi import HTTPException
        from zlengine import api, config as cfgmod, storage

        old_dir = cfgmod.DATA_DIR
        with tempfile.TemporaryDirectory() as d:
            cfgmod.DATA_DIR = d
            try:
                self.assertEqual(cfgmod.DEFAULT_CONFIG["alerts"]["repeat_minutes"], 5)
                api.api_put_config({"alerts": {"push_url": "https://ntfy.sh/my-test-topic",
                                                 "repeat_minutes": 10}})
                saved = cfgmod.load_config(storage.open_db())
                self.assertEqual(saved["alerts"]["push_url"], "https://ntfy.sh/my-test-topic")
                self.assertEqual(saved["alerts"]["repeat_minutes"], 10)
                feed = json.loads(api.api_alerts(limit=30).body)
                self.assertEqual(feed["repeat_seconds"], 600)
                with self.assertRaises(HTTPException):
                    api.api_put_config({"alerts": {"push_url": "not-a-url"}})
                for bad in (-1, 1441, "soon"):
                    with self.assertRaises(HTTPException):
                        api.api_put_config({"alerts": {"repeat_minutes": bad}})
                api.api_put_config({"alerts": {"repeat_minutes": 0}})
                self.assertEqual(json.loads(api.api_alerts(limit=30).body)["repeat_seconds"], 0)
                with self.assertRaises(HTTPException):
                    api.api_put_config({"model": {"train_frac": 0.9, "val_frac": 0.2}})
                self.assertEqual(cfgmod.load_config(storage.open_db())["alerts"]["push_url"],
                                 "https://ntfy.sh/my-test-topic")
            finally:
                cfgmod.DATA_DIR = old_dir


if __name__ == "__main__":
    unittest.main(verbosity=2)

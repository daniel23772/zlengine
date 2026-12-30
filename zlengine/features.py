"""Feature engineering and labels. Every feature uses data up to the bar close only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import INDICATOR_COLUMNS, align_htf, zero_lag

SYMBOL_CODES = {"XAUUSD": 0, "BTCUSD": 1, "EURUSD": 2, "USDCAD": 3}

FEATURES = [
    "trend", "htf_trend", "trend_agree",
    "dist_zlema_atr", "dist_upper_atr", "dist_lower_atr",
    "zlema_slope_1", "zlema_slope_3", "zlema_slope_5",
    "atr_pct", "atr_ratio_20", "bar_range_atr",
    "ret_1", "ret_3", "ret_5", "ret_10", "ret_20",
    "close_pos_20", "vol_ratio_10",
    "trend_age", "bars_since_bull_flip", "bars_since_bear_flip",
    "bars_since_bull_entry", "bars_since_bear_entry",
    "htf_dist_zlema_atr", "htf_trend_age", "htf_zlema_slope",
    "htf_bull_flip", "htf_bear_flip",
    "hour_sin", "hour_cos", "dow", "symbol_code",
]


def _bars_since(flag: np.ndarray) -> np.ndarray:
    n = len(flag)
    idx = np.arange(n)
    last = np.maximum.accumulate(np.where(flag, idx, -10**9))
    res = idx - last
    res[last < 0] = 999
    return np.minimum(res, 999).astype(float)


def _trend_age(trend: np.ndarray) -> np.ndarray:
    n = len(trend)
    out = np.zeros(n, dtype=float)
    age = 0
    for i in range(1, n):
        age = age + 1 if trend[i] == trend[i - 1] else 0
        out[i] = min(age, 500)
    return out


def _bars_to_next(flag: np.ndarray) -> np.ndarray:
    """Number of bars until the next True strictly after each bar (large if none)."""
    n = len(flag)
    idx = np.arange(n)
    nxt = np.minimum.accumulate(np.where(flag, idx, n)[::-1])[::-1]
    nxt = np.concatenate((nxt[1:], [n]))
    return (nxt - idx).astype(int)


def build_frame(exec_df: pd.DataFrame, htf_df: pd.DataFrame | None, strategy: dict,
                symbol: str) -> pd.DataFrame:
    """Execution-timeframe frame with indicator states, HTF context and features."""
    length = int(strategy.get("length", 70))
    mult = float(strategy.get("mult", 1.2))
    exec_tf = int(strategy["exec_tf"])
    htf_tf = int(strategy["htf_tf"])
    horizon = int(strategy["horizon"])

    ex = zero_lag(exec_df, length, mult)
    feat = pd.DataFrame({"epoch": exec_df["epoch"].to_numpy(dtype=np.int64)})
    for c in ("open", "high", "low", "close"):
        feat[c] = exec_df[c].to_numpy(dtype=float)
    for c in INDICATOR_COLUMNS:
        feat[c] = ex[c].to_numpy()
    feat["trend"] = feat["trend"].astype(int)
    for c in ("bull_flip", "bear_flip", "entry_bull", "entry_bear"):
        feat[c] = feat[c].astype(bool)

    close = feat["close"]
    high = feat["high"]
    low = feat["low"]
    atr = feat["atr"].replace(0.0, np.nan)
    zlema = feat["zlema"]

    with np.errstate(all="ignore"):
        feat["dist_zlema_atr"] = (close - zlema) / atr
        feat["dist_upper_atr"] = (close - feat["upper"]) / atr
        feat["dist_lower_atr"] = (close - feat["lower"]) / atr
        for k in (1, 3, 5):
            feat[f"zlema_slope_{k}"] = (zlema - zlema.shift(k)) / atr
        feat["atr_pct"] = atr / close
        feat["atr_ratio_20"] = atr / atr.rolling(20, min_periods=10).median()
        feat["bar_range_atr"] = (high - low) / atr
        for k in (1, 3, 5, 10, 20):
            feat[f"ret_{k}"] = (close - close.shift(k)) / atr
        rng = high.rolling(20, min_periods=20).max() - low.rolling(20, min_periods=20).min()
        feat["close_pos_20"] = (close - low.rolling(20, min_periods=20).min()) / rng.replace(0.0, np.nan)
        feat["vol_ratio_10"] = close.diff().rolling(10, min_periods=10).std() / atr
        feat["trend_age"] = _trend_age(feat["trend"].to_numpy())
        feat["bars_since_bull_flip"] = _bars_since(feat["bull_flip"].to_numpy())
        feat["bars_since_bear_flip"] = _bars_since(feat["bear_flip"].to_numpy())
        feat["bars_since_bull_entry"] = _bars_since(feat["entry_bull"].to_numpy())
        feat["bars_since_bear_entry"] = _bars_since(feat["entry_bear"].to_numpy())

    # ---- higher timeframe context (no lookahead)
    htf_vals = {k: np.full(len(feat), np.nan) for k in
                ("htf_trend", "htf_trend_age", "htf_zlema_slope", "htf_dist_zlema_atr",
                 "htf_bull_flip", "htf_bear_flip")}
    if htf_df is not None and len(htf_df) > 0:
        ht = zero_lag(htf_df, length, mult)
        h_close = htf_df["close"].to_numpy(dtype=float)
        h_atr = ht["atr"].to_numpy(dtype=float)
        h_z = ht["zlema"].to_numpy(dtype=float)
        h_trend = ht["trend"].to_numpy(dtype=int)
        h_age = _trend_age(h_trend)
        with np.errstate(all="ignore"):
            h_slope = (ht["zlema"] - ht["zlema"].shift(1)).to_numpy() / h_atr
            h_dist = (h_close - h_z) / h_atr
        htf_vals = align_htf(
            feat["epoch"].to_numpy(), htf_df["epoch"].to_numpy(dtype=np.int64), htf_tf,
            {"htf_trend": h_trend, "htf_trend_age": h_age, "htf_zlema_slope": h_slope,
             "htf_dist_zlema_atr": h_dist,
             "htf_bull_flip": ht["bull_flip"].to_numpy().astype(float),
             "htf_bear_flip": ht["bear_flip"].to_numpy().astype(float)},
            exec_tf,
        )
    for k, v in htf_vals.items():
        feat[k] = v
    with np.errstate(all="ignore"):
        feat["trend_agree"] = feat["trend"] * feat["htf_trend"]

    # ---- time of day (UTC) and symbol identity
    ts = pd.to_datetime(feat["epoch"], unit="s", utc=True)
    hour = ts.dt.hour + ts.dt.minute / 60.0
    feat["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    feat["dow"] = (((feat["epoch"].to_numpy(dtype=np.int64) // 86400) + 3) % 7).astype(float)
    feat["symbol_code"] = float(SYMBOL_CODES.get(symbol, 9))

    feat = feat.replace([np.inf, -np.inf], np.nan)
    return add_labels(feat, horizon)


def add_labels(feat: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Future outcomes relative to each bar close (look-ahead; labels only)."""
    n = len(feat)
    close = feat["close"].to_numpy(dtype=float)
    high = feat["high"].to_numpy(dtype=float)
    low = feat["low"].to_numpy(dtype=float)
    atr = feat["atr"].to_numpy(dtype=float)
    h = int(horizon)

    bars_to_up = _bars_to_next(feat["bull_flip"].to_numpy(dtype=bool))
    bars_to_dn = _bars_to_next(feat["bear_flip"].to_numpy(dtype=bool))
    feat["bars_to_up"] = bars_to_up
    feat["bars_to_dn"] = bars_to_dn
    feat["y_up"] = (bars_to_up <= h).astype(float)
    feat["y_dn"] = (bars_to_dn <= h).astype(float)

    # max high / min low over the next h bars: t+1 .. t+h
    fut_high = pd.Series(high)[::-1].rolling(h, min_periods=1).max().to_numpy()[::-1]
    fut_high = np.concatenate((fut_high[1:], [np.nan]))
    fut_low = pd.Series(low)[::-1].rolling(h, min_periods=1).min().to_numpy()[::-1]
    fut_low = np.concatenate((fut_low[1:], [np.nan]))
    with np.errstate(all="ignore"):
        feat["mfe_up"] = (fut_high - close) / atr
        feat["mae_up"] = (close - fut_low) / atr
        feat["mfe_dn"] = (close - fut_low) / atr
        feat["mae_dn"] = (fut_high - close) / atr

    # the last `h` bars do not have a complete horizon
    if n > 0:
        tail = np.arange(n) > (n - 1 - h)
        cols = ["y_up", "y_dn", "mfe_up", "mae_up", "mfe_dn", "mae_dn"]
        feat.loc[tail, cols] = np.nan
    return feat

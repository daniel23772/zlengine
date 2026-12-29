"""Exact Python port of the Pine Script v5 indicator:

    Zero Lag Trend Signals (MTF) [AlgoAlpha]  (Mozilla Public License 2.0)

Pine semantics reproduced here
------------------------------
lag        = math.floor((length - 1) / 2)
zlema      = ta.ema(src + (src - src[lag]), length)
             ta.ema: alpha = 2 / (length + 1); first value = SMA of the first
             `length` non-na values; na before that.
volatility = ta.highest(ta.atr(length), length * 3) * mult
             ta.atr = ta.rma(ta.tr(true), length); ta.rma alpha = 1 / length,
             first value = SMA of the first `length` values.
             ta.highest: na until a full window exists.
trend      = 0 initially
             trend := 1  when ta.crossover(close, zlema + volatility)
             trend := -1 when ta.crossunder(close, zlema - volatility)
major BUY / SELL  : ta.crossover(trend, 0) / ta.crossunder(trend, 0)
small entry arrow : ta.crossover(close, zlema)  and trend == 1  and trend[1] == 1
                    ta.crossunder(close, zlema) and trend == -1 and trend[1] == -1
"""
from __future__ import annotations

import numpy as np
import pandas as pd

INDICATOR_COLUMNS = [
    "zlema", "atr", "volatility", "upper", "lower", "trend",
    "bull_flip", "bear_flip", "entry_bull", "entry_bear",
]


def _ema(values: np.ndarray, length: int) -> np.ndarray:
    """Pine ta.ema: na values are ignored, SMA seed of first `length` valid values."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    out = np.full(n, np.nan)
    valid_idx = np.flatnonzero(~np.isnan(v))
    if len(valid_idx) < length:
        return out
    vals = v[valid_idx]
    alpha = 2.0 / (length + 1.0)
    res = np.full(len(vals), np.nan)
    prev = vals[:length].mean()
    res[length - 1] = prev
    for i in range(length, len(vals)):
        prev = alpha * vals[i] + (1.0 - alpha) * prev
        res[i] = prev
    out[valid_idx] = res
    return out


def _rma(values: np.ndarray, length: int) -> np.ndarray:
    """Pine ta.rma: alpha = 1 / length, first value = SMA of the first `length` values."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    out = np.full(n, np.nan)
    valid_idx = np.flatnonzero(~np.isnan(v))
    if len(valid_idx) < length:
        return out
    vals = v[valid_idx]
    alpha = 1.0 / length
    res = np.full(len(vals), np.nan)
    prev = vals[:length].mean()
    res[length - 1] = prev
    for i in range(length, len(vals)):
        prev = alpha * vals[i] + (1.0 - alpha) * prev
        res[i] = prev
    out[valid_idx] = res
    return out


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """ta.tr(true): high - low on the first bar, else max of the three ranges."""
    n = len(close)
    tr = np.empty(n, dtype=float)
    if n == 0:
        return tr
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    return tr


def zero_lag(df: pd.DataFrame, length: int = 70, mult: float = 1.2) -> pd.DataFrame:
    """Compute the Zero Lag indicator on an OHLC frame (ascending time order).

    Returns a DataFrame with the same index and the columns in INDICATOR_COLUMNS.
    """
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    n = len(close)
    lag = int(np.floor((length - 1) / 2))

    # src + (src - src[lag])
    adjusted = np.full(n, np.nan)
    if n > lag:
        adjusted[lag:] = close[lag:] + (close[lag:] - close[: n - lag])
    zlema = _ema(adjusted, length)

    atr = _rma(true_range(high, low, close), length)
    h = int(length * 3)
    if n >= h:
        highest = pd.Series(atr).rolling(h, min_periods=h).max().to_numpy()
    else:
        highest = np.full(n, np.nan)
    volatility = highest * mult
    upper = zlema + volatility
    lower = zlema - volatility

    trend = np.zeros(n, dtype=np.int8)
    for i in range(1, n):
        t = trend[i - 1]
        pz, pv, c = zlema[i - 1], volatility[i - 1], close[i - 1]
        if not (np.isnan(pz) or np.isnan(pv) or np.isnan(zlema[i]) or np.isnan(volatility[i])):
            if c <= pz + pv and close[i] > zlema[i] + volatility[i]:
                t = 1
            if c >= pz - pv and close[i] < zlema[i] - volatility[i]:
                t = -1
        trend[i] = t

    prev_trend = np.concatenate(([0], trend[:-1])).astype(np.int8)
    prev_close = np.concatenate(([np.nan], close[:-1]))
    prev_zlema = np.concatenate(([np.nan], zlema[:-1]))

    cross_over_zlema = (prev_close <= prev_zlema) & (close > zlema)
    cross_under_zlema = (prev_close >= prev_zlema) & (close < zlema)

    out = pd.DataFrame(index=df.index)
    out["zlema"] = zlema
    out["atr"] = atr
    out["volatility"] = volatility
    out["upper"] = upper
    out["lower"] = lower
    out["trend"] = trend.astype(int)
    # Major BUY / SELL: ta.crossover(trend, 0) / ta.crossunder(trend, 0)
    out["bull_flip"] = ((trend == 1) & (prev_trend <= 0)).astype(bool)
    out["bear_flip"] = ((trend == -1) & (prev_trend >= 0)).astype(bool)
    # Small arrows (continuation entries)
    out["entry_bull"] = cross_over_zlema & (trend == 1) & (prev_trend == 1)
    out["entry_bear"] = cross_under_zlema & (trend == -1) & (prev_trend == -1)
    return out


def align_htf(exec_epoch: np.ndarray, htf_epoch: np.ndarray, htf_tf: int, values: dict,
              exec_tf: int) -> dict:
    """Map higher-timeframe values onto execution bars without lookahead.

    A higher-timeframe bar is visible to an execution bar only after it has
    closed: htf_open + htf_tf <= exec_open + exec_tf.  This matches
    request.security(..., lookahead off) evaluated at the execution bar close.
    """
    close_time = np.asarray(htf_epoch, dtype=np.int64) + int(htf_tf)
    pos = np.searchsorted(close_time, np.asarray(exec_epoch, dtype=np.int64) + int(exec_tf),
                          side="right") - 1
    out = {}
    for name, arr in values.items():
        a = np.asarray(arr)
        is_float = a.dtype.kind == "f"
        res = np.full(len(exec_epoch), np.nan if is_float else 0, dtype=float if is_float else a.dtype)
        ok = pos >= 0
        res[ok] = a[pos[ok]]
        out[name] = res
    return out


def warmup_bars(length: int = 70, htf_tf: int = 900, exec_tf: int = 60) -> int:
    """Bars needed before zlema and volatility are both defined on execution bars."""
    # ATR is valid from bar length-1; highest(ATR, length*3) needs length*3 values.
    own = (length - 1) + (length * 3 - 1)
    htf_ratio = max(1, int(round(htf_tf / exec_tf)))
    return int(own + own * htf_ratio)

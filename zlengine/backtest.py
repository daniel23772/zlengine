"""Backtest engine: Zero Lag baseline vs ML-assisted signals.

Rules (same lifecycle for both strategies):
  - One position per symbol at a time; entries and exits at bar close.
  - Entry filter: higher-timeframe Zero Lag trend must agree with the trade
    direction (htf_trend == +1 for longs, -1 for shorts).
  - Baseline entries: major Zero Lag flip in the trade direction, or the small
    continuation arrow in the trade direction.
  - ML entries: the same, plus an early entry when the direction is not yet
    confirmed by Zero Lag and the early-transition probability passes the
    entry threshold while the higher-timeframe filter agrees.
  - Initial stop: entry close minus/plus the Zero Lag band width (volatility)
    at the entry bar; it is fixed for the life of the trade.
  - Exits: opposite major Zero Lag flip at bar close, stop hit inside the bar,
    or (ML only) trend-exhaustion probability above the exhaust threshold.
  - Cost: `cost` price units per side (spread + slippage), applied on entry and exit.
  - Result unit: R = PnL / initial stop distance; equity curve is cumulative R.
"""
from __future__ import annotations

import numpy as np


def _close_trade(pos: dict, exit_idx: int, exit_price_raw: float, reason: str, cost: float,
                 epoch: np.ndarray) -> dict:
    side = pos["side"]
    fill = exit_price_raw - side * cost
    pnl = side * (fill - pos["entry_price"])
    risk = pos["risk"]
    return {
        "side": side,
        "entry_epoch": int(pos["entry_epoch"]),
        "entry_price": float(pos["entry_price"]),
        "exit_epoch": int(epoch[exit_idx]),
        "exit_price": float(fill),
        "reason": reason,
        "pnl_price": float(pnl),
        "r_multiple": float(pnl / risk) if risk > 0 else 0.0,
        "bars_held": int(exit_idx - pos["bar_idx"]),
        "early": bool(pos["early"]),
        "prob": pos["prob"],
    }


def _simulate(feat, probs, mode: str, strategy: dict, cost: float, start_epoch: int,
              end_epoch: int) -> list[dict]:
    epoch = feat["epoch"].to_numpy(dtype=np.int64)
    high = feat["high"].to_numpy(dtype=float)
    low = feat["low"].to_numpy(dtype=float)
    close = feat["close"].to_numpy(dtype=float)
    atr = feat["atr"].to_numpy(dtype=float)
    vol = feat["volatility"].to_numpy(dtype=float)
    trend = feat["trend"].to_numpy(dtype=int)
    htf = feat["htf_trend"].to_numpy(dtype=float)
    bull_flip = feat["bull_flip"].to_numpy(dtype=bool)
    bear_flip = feat["bear_flip"].to_numpy(dtype=bool)
    entry_bull = feat["entry_bull"].to_numpy(dtype=bool)
    entry_bear = feat["entry_bear"].to_numpy(dtype=bool)

    entry_thr = float(strategy.get("entry_threshold", 0.6))
    exhaust_thr = float(strategy.get("exhaust_threshold", 0.65))
    if mode == "ml":
        p_up_e = probs["prob_up_early"].to_numpy(dtype=float)
        p_dn_e = probs["prob_down_early"].to_numpy(dtype=float)
        p_up_x = probs["prob_up_exhaust"].to_numpy(dtype=float)
        p_dn_x = probs["prob_down_exhaust"].to_numpy(dtype=float)

    valid = (epoch >= start_epoch) & (epoch <= end_epoch) & np.isfinite(atr) & np.isfinite(vol)
    idxs = np.flatnonzero(valid)
    if len(idxs) == 0:
        return []

    trades: list[dict] = []
    pos: dict | None = None
    last_i = int(idxs[-1])
    for i in idxs:
        c = float(close[i])
        if pos is not None:
            side = pos["side"]
            stopped = (side == 1 and low[i] <= pos["stop"]) or (side == -1 and high[i] >= pos["stop"])
            if stopped:
                trades.append(_close_trade(pos, i, pos["stop"], "stop", cost, epoch))
                pos = None
            else:
                reason = None
                if side == 1 and bear_flip[i]:
                    reason = "flip"
                elif side == -1 and bull_flip[i]:
                    reason = "flip"
                elif mode == "ml":
                    if side == 1 and np.isfinite(p_up_x[i]) and p_up_x[i] >= exhaust_thr:
                        reason = "exhaust"
                    elif side == -1 and np.isfinite(p_dn_x[i]) and p_dn_x[i] >= exhaust_thr:
                        reason = "exhaust"
                if reason:
                    trades.append(_close_trade(pos, i, c, reason, cost, epoch))
                    pos = None
        if pos is not None:
            continue

        long_sig = short_sig = False
        early = False
        prob_val = None
        if mode == "zl":
            long_sig = bool((bull_flip[i] or entry_bull[i]) and htf[i] == 1)
            short_sig = bool((bear_flip[i] or entry_bear[i]) and htf[i] == -1)
        else:
            pe = p_up_e[i]
            early_long = bool(trend[i] != 1 and np.isfinite(pe) and pe >= entry_thr and htf[i] == 1)
            long_sig = bool(early_long or ((bull_flip[i] or entry_bull[i]) and htf[i] == 1))
            pd_ = p_dn_e[i]
            early_short = bool(trend[i] != -1 and np.isfinite(pd_) and pd_ >= entry_thr and htf[i] == -1)
            short_sig = bool(early_short or ((bear_flip[i] or entry_bear[i]) and htf[i] == -1))
            if early_long and not short_sig:
                early, prob_val = True, float(pe)
            elif early_short and not long_sig:
                early, prob_val = True, float(pd_)
            elif (long_sig or short_sig) and not early:
                prob_val = None

        if long_sig and not short_sig:
            pos = {"side": 1, "entry_epoch": int(epoch[i]), "entry_price": c + cost, "stop": c - vol[i],
                   "risk": float(vol[i]), "bar_idx": int(i), "early": early, "prob": prob_val}
        elif short_sig and not long_sig:
            pos = {"side": -1, "entry_epoch": int(epoch[i]), "entry_price": c - cost, "stop": c + vol[i],
                   "risk": float(vol[i]), "bar_idx": int(i), "early": early, "prob": prob_val}
    if pos is not None:
        trades.append(_close_trade(pos, last_i, float(close[last_i]), "end", cost, epoch))
    return trades


def trade_metrics(trades: list[dict]) -> dict:
    n = len(trades)
    if n == 0:
        return {"trades": 0, "win_rate": None, "total_r": 0.0, "avg_r": None, "profit_factor": None,
                "max_drawdown_r": 0.0, "avg_win_r": None, "avg_loss_r": None, "early_trades": 0,
                "long_trades": 0, "short_trades": 0, "net_price": 0.0, "exposure_bars": 0}
    rs = np.array([t["r_multiple"] for t in trades], dtype=float)
    wins = rs[rs > 0]
    losses = rs[rs < 0]
    equity = np.cumsum(rs)
    curve = np.concatenate(([0.0], equity))
    peak = np.maximum.accumulate(curve)
    dd = peak - curve
    return {
        "trades": n,
        "win_rate": float((rs > 0).mean()),
        "total_r": float(rs.sum()),
        "avg_r": float(rs.mean()),
        "profit_factor": float(wins.sum() / abs(losses.sum())) if losses.sum() < 0 else None,
        "max_drawdown_r": float(dd.max()),
        "avg_win_r": float(wins.mean()) if len(wins) else None,
        "avg_loss_r": float(losses.mean()) if len(losses) else None,
        "early_trades": int(sum(t["early"] for t in trades)),
        "long_trades": int(sum(t["side"] == 1 for t in trades)),
        "short_trades": int(sum(t["side"] == -1 for t in trades)),
        "net_price": float(sum(t["pnl_price"] for t in trades)),
        "exposure_bars": int(sum(t["bars_held"] for t in trades)),
    }


def _equity_curve(trades: list[dict], start_epoch: int) -> list[list[float]]:
    curve = [[int(start_epoch), 0.0]]
    total = 0.0
    for t in trades:
        total += t["r_multiple"]
        curve.append([int(t["exit_epoch"]), round(float(total), 6)])
    return curve


def run_symbol_backtest(feat, probs_holdout, strategy: dict, cost: float,
                        start_epoch: int) -> dict:
    """Baseline vs ML on the same out-of-sample window [start_epoch, end]."""
    end_epoch = int(feat["epoch"].max())
    out = {"start_epoch": int(start_epoch), "end_epoch": end_epoch, "cost": float(cost),
           "horizon": int(strategy["horizon"])}
    for mode in ("zl", "ml"):
        trades = _simulate(feat, probs_holdout, mode, strategy, cost, int(start_epoch), end_epoch)
        out["baseline" if mode == "zl" else "ml"] = {
            "metrics": trade_metrics(trades),
            "equity": _equity_curve(trades, int(start_epoch)),
            "trades": trades,
        }
    return out

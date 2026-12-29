"""Evaluation of early predictions.

Answers the questions that define a successful early prediction:
  - Did the market actually reverse (did Zero Lag flip within the horizon)?
  - How early was the prediction (bars before the Zero Lag confirmation)?
  - How much favourable movement followed (MFE, in ATR)?
  - How much adverse movement occurred first (MAE, and whether 1 ATR of adverse
    movement arrived before 1 ATR of favourable movement)?
  - Would the prediction have improved the actual trade compared with waiting
    for Zero Lag (entry price improvement and PnL at the same exit)?
"""
from __future__ import annotations

import numpy as np

DEFAULT_THRESHOLDS = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)


def _next_index_after(flag: np.ndarray) -> np.ndarray:
    n = len(flag)
    idx = np.arange(n)
    nxt = np.minimum.accumulate(np.where(flag, idx, n)[::-1])[::-1]
    return np.concatenate((nxt[1:], [n]))


def signal_outcome(close, high, low, atr, bull_flip, bear_flip, idx: int, direction: str,
                   horizon: int) -> dict | None:
    """Outcome of one early signal at bar `idx`. None if the horizon is incomplete."""
    n = len(close)
    idx = int(idx)
    h = int(horizon)
    if idx < 0 or idx + h > n - 1 or not np.isfinite(atr[idx]) or atr[idx] <= 0:
        return None
    a = float(atr[idx])
    entry = float(close[idx])
    side = 1 if direction == "up" else -1
    conf_flip = bull_flip if side == 1 else bear_flip   # confirmation: Zero Lag flips to our side
    opp_flip = bear_flip if side == 1 else bull_flip    # exit: Zero Lag flips to the other side

    fut_high = high[idx + 1: idx + 1 + h]
    fut_low = low[idx + 1: idx + 1 + h]
    if side == 1:
        fav = (fut_high - entry) / a
        adv = (entry - fut_low) / a
    else:
        fav = (entry - fut_low) / a
        adv = (fut_high - entry) / a
    peak = int(np.argmax(fav))
    mfe = float(np.max(fav))
    mae = float(np.max(adv))
    mae_before_peak = float(np.max(adv[:peak + 1]))
    hit_fav = np.flatnonzero(fav >= 1.0)
    hit_adv = np.flatnonzero(adv >= 1.0)
    adverse_first = None
    if len(hit_fav) or len(hit_adv):
        tf = int(hit_fav[0]) if len(hit_fav) else 10**9
        ta = int(hit_adv[0]) if len(hit_adv) else 10**9
        adverse_first = bool(ta < tf)

    out = {
        "mfe_atr": round(mfe, 4), "mae_atr": round(mae, 4),
        "mae_before_peak_atr": round(mae_before_peak, 4),
        "adverse_first": adverse_first,
        "confirmed": False,
    }
    lead = None
    for k in range(1, h + 1):
        if conf_flip[idx + k]:
            lead = k
            break
    if lead is not None:
        ci = idx + lead
        nxt = _next_index_after(opp_flip)
        ex = int(nxt[ci]) if nxt[ci] < n else n - 1
        ex = max(ex, ci)
        exit_price = float(close[ex])
        seg = low[idx + 1: ci + 1] if side == 1 else high[idx + 1: ci + 1]
        heat = (entry - float(np.min(seg))) / a if side == 1 else (float(np.max(seg)) - entry) / a
        out.update({
            "confirmed": True,
            "lead_bars": lead,
            "zl_entry_price": round(float(close[ci]), 8),
            "exit_epoch_offset_bars": ex - idx,
            "improvement_atr": round(side * (float(close[ci]) - entry) / a, 4),
            "pnl_ml_atr": round(side * (exit_price - entry) / a, 4),
            "pnl_zl_atr": round(side * (exit_price - float(close[ci])) / a, 4),
            "heat_before_confirm_atr": round(float(heat), 4),
        })
    return out


def _precompute(feat, direction: str, horizon: int) -> dict:
    """Per-bar outcome arrays for one direction (NaN where incomplete)."""
    close = feat["close"].to_numpy(dtype=float)
    high = feat["high"].to_numpy(dtype=float)
    low = feat["low"].to_numpy(dtype=float)
    atr = feat["atr"].to_numpy(dtype=float)
    n = len(close)
    up = direction == "up"
    bars_to = feat["bars_to_up" if up else "bars_to_dn"].to_numpy(dtype=int)
    opp_flip = feat["bear_flip" if up else "bull_flip"].to_numpy(dtype=bool)
    side = 1 if up else -1
    next_opp = _next_index_after(opp_flip)
    keys = ["mfe", "mae", "mae_before_peak", "adverse_first", "confirmed", "lead", "exit_idx",
            "improvement_atr", "pnl_ml_atr", "pnl_zl_atr", "heat_atr"]
    res = {k: np.full(n, np.nan) for k in keys}
    res["mfe"] = feat["mfe_up" if up else "mfe_dn"].to_numpy(dtype=float)
    res["mae"] = feat["mae_up" if up else "mae_dn"].to_numpy(dtype=float)

    for t in range(0, max(0, n - horizon)):
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        entry = close[t]
        fh = high[t + 1: t + 1 + horizon]
        fl = low[t + 1: t + 1 + horizon]
        if side == 1:
            fav = (fh - entry) / a
            adv = (entry - fl) / a
        else:
            fav = (entry - fl) / a
            adv = (fh - entry) / a
        peak = int(np.argmax(fav))
        res["mae_before_peak"][t] = float(np.max(adv[:peak + 1]))
        hf = np.flatnonzero(fav >= 1.0)
        ha = np.flatnonzero(adv >= 1.0)
        if len(hf) or len(ha):
            res["adverse_first"][t] = 1.0 if (ha[0] if len(ha) else 10**9) < (hf[0] if len(hf) else 10**9) else 0.0
        b = int(bars_to[t])
        if b <= horizon:
            ci = t + b
            ex = int(next_opp[ci]) if next_opp[ci] < n else n - 1
            ex = max(ex, ci)
            exit_price = close[ex]
            res["confirmed"][t] = 1.0
            res["lead"][t] = float(b)
            res["exit_idx"][t] = float(ex)
            res["improvement_atr"][t] = side * (close[ci] - entry) / a
            res["pnl_ml_atr"][t] = side * (exit_price - entry) / a
            res["pnl_zl_atr"][t] = side * (exit_price - close[ci]) / a
            seg = low[t + 1: ci + 1] if side == 1 else high[t + 1: ci + 1]
            res["heat_atr"][t] = float((entry - np.min(seg)) / a if side == 1
                                       else (np.max(seg) - entry) / a)
    return res


def _mean(a) -> float | None:
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if len(a) else None


def _median(a) -> float | None:
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else None


def _summary(sig_idx: np.ndarray, pre: dict) -> dict:
    n = int(len(sig_idx))
    if n == 0:
        return {"n_signals": 0}
    conf = pre["confirmed"][sig_idx] == 1.0
    n_conf = int(conf.sum())
    lead = pre["lead"][sig_idx][conf]
    improved = pre["improvement_atr"][sig_idx][conf]
    out = {
        "n_signals": n,
        "hit_rate": round(float(conf.mean()), 4),
        "mean_lead_bars": round(_mean(lead), 3) if n_conf else None,
        "median_lead_bars": _median(lead) if n_conf else None,
        "mean_mfe_atr": None if _mean(pre["mfe"][sig_idx]) is None else round(_mean(pre["mfe"][sig_idx]), 4),
        "median_mfe_atr": None if _median(pre["mfe"][sig_idx]) is None else round(_median(pre["mfe"][sig_idx]), 4),
        "mean_mae_atr": None if _mean(pre["mae"][sig_idx]) is None else round(_mean(pre["mae"][sig_idx]), 4),
        "mean_mae_before_peak_atr": (None if _mean(pre["mae_before_peak"][sig_idx]) is None
                                     else round(_mean(pre["mae_before_peak"][sig_idx]), 4)),
        "adverse_first_rate": (None if _mean(pre["adverse_first"][sig_idx]) is None
                               else round(_mean(pre["adverse_first"][sig_idx]), 4)),
        "matched_zl_trades": n_conf,
        "mean_entry_improvement_atr": round(_mean(improved), 4) if n_conf else None,
        "median_entry_improvement_atr": round(_median(improved), 4) if n_conf else None,
        "pct_better_entry": round(float((improved > 0).mean()), 4) if n_conf else None,
        "mean_pnl_ml_atr": round(_mean(pre["pnl_ml_atr"][sig_idx][conf]), 4) if n_conf else None,
        "mean_pnl_zl_atr": round(_mean(pre["pnl_zl_atr"][sig_idx][conf]), 4) if n_conf else None,
        "mean_heat_before_confirm_atr": (round(_mean(pre["heat_atr"][sig_idx][conf]), 4)
                                         if n_conf else None),
    }
    return out


def early_signal_report(feat, probs, strategy: dict, thresholds=None,
                        start_epoch: float | None = None) -> dict:
    """Quality report for early (pre-confirmation) signals on the given rows."""
    horizon = int(strategy["horizon"])
    entry_thr = float(strategy.get("entry_threshold", 0.6))
    thresholds = sorted(set([round(float(t), 2) for t in (thresholds or DEFAULT_THRESHOLDS)] + [round(entry_thr, 2)]))
    n = len(feat)
    epoch = feat["epoch"].to_numpy(dtype=np.int64)
    t_all = np.arange(n)
    start_epoch = -10**18 if start_epoch is None else start_epoch
    trend = feat["trend"].to_numpy(dtype=int)
    htf = feat["htf_trend"].to_numpy(dtype=float)
    complete = t_all <= (n - 1 - horizon)
    base_ok = (epoch >= start_epoch) & complete

    report = {"horizon": horizon, "entry_threshold": entry_thr, "directions": {}}
    for direction, prob_col, side in (("up", "prob_up_early", 1), ("down", "prob_down_early", -1)):
        pre = _precompute(feat, direction, horizon)
        prob = probs[prob_col].to_numpy(dtype=float)
        eligible = base_ok & np.isfinite(prob) & np.isfinite(pre["mfe"])
        eligible &= (trend != side)
        htf_ok = (htf == side)
        per_thr = {}
        for thr in thresholds:
            sig = np.flatnonzero(eligible & (prob >= thr))
            s = _summary(sig, pre)
            s["htf_filtered"] = _summary(sig[htf_ok[sig]], pre)
            per_thr[f"{thr:.2f}"] = s
        key = f"{entry_thr:.2f}"
        report["directions"][direction] = {
            "prob_col": prob_col,
            "thresholds": per_thr,
            "configured": per_thr[key],
        }
    return report


def compact_report(report: dict) -> dict:
    """Small subset for the dashboard: configured threshold per direction."""
    out = {"horizon": report.get("horizon"), "entry_threshold": report.get("entry_threshold")}
    for d, body in report.get("directions", {}).items():
        c = body.get("configured", {})
        out[d] = {k: c.get(k) for k in
                  ("n_signals", "hit_rate", "median_lead_bars", "mean_mfe_atr", "mean_mae_atr",
                   "adverse_first_rate", "pct_better_entry", "mean_entry_improvement_atr",
                   "mean_pnl_ml_atr", "mean_pnl_zl_atr")}
        out[d]["htf_filtered"] = {k: (c.get("htf_filtered") or {}).get(k) for k in
                                  ("n_signals", "hit_rate", "mean_entry_improvement_atr")}
    return out

"""Compare the engine's Zero Lag calculation with a TradingView chart-data export.

How to produce the CSV:
  1. Add tools/zerolag_tv_check.pine to a TradingView chart of the instrument
     and timeframe you want to check (same settings used in the engine).
  2. Chart menu -> Export chart data -> download CSV.
  3. Run:  python -m zlengine verify --csv your_export.csv
The CSV must contain the engine's OHLC columns and the plots "ZL Basis" and
"ZL Trend" (and optionally "ZL Upper", "ZL Lower", "ZL Bull Flip", "ZL Bear Flip").
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .indicators import zero_lag


def _find(cols: list[str], *needles: str) -> str | None:
    for c in cols:
        low = c.strip().lower()
        if any(n in low for n in needles):
            return c
    return None


def verify_csv(path: str, length: int = 70, mult: float = 1.2, verbose: bool = True) -> dict:
    df = pd.read_csv(path)
    cols = list(df.columns)
    tcol = _find(cols, "time", "date")
    oc = {k: _find(cols, k) for k in ("open", "high", "low", "close")}
    if tcol is None or any(v is None for v in oc.values()):
        raise ValueError(f"CSV needs a time column and open/high/low/close columns; found {cols}")
    zcol = _find(cols, "zl basis", "zero lag basis")
    trcol = _find(cols, "zl trend", "zero lag trend")
    upcol = _find(cols, "zl upper")
    locol = _find(cols, "zl lower")
    bfcol = _find(cols, "zl bull flip")
    sfcol = _find(cols, "zl bear flip")

    out_df = pd.DataFrame({
        "open": df[oc["open"]].astype(float), "high": df[oc["high"]].astype(float),
        "low": df[oc["low"]].astype(float), "close": df[oc["close"]].astype(float),
    })
    ind = zero_lag(out_df, length=length, mult=mult)
    res: dict = {"rows": int(len(df)), "length": length, "mult": mult, "checks": {}}

    def _num(col):
        return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float) if col else None

    def _cmp(name: str, ours: np.ndarray, theirs: np.ndarray | None, tol_rel: float = 1e-4):
        if theirs is None:
            res["checks"][name] = {"available": False}
            return
        ok = np.isfinite(ours) & np.isfinite(theirs)
        n_ok = int(ok.sum())
        n_na_diff = int((np.isfinite(ours) != np.isfinite(theirs)).sum())
        if n_ok == 0:
            res["checks"][name] = {"available": True, "compared": 0, "note": "no overlapping numeric rows"}
            return
        diff = np.abs(ours[ok] - theirs[ok])
        tol = np.maximum(tol_rel * np.abs(theirs[ok]), 1e-9)
        bad = diff > tol
        entry = {"available": True, "compared": n_ok, "mismatches": int(bad.sum()),
                 "na_mismatches": n_na_diff, "max_abs_diff": float(diff.max())}
        if bad.any():
            idx = np.flatnonzero(ok)[bad][:5]
            entry["first_mismatches"] = [
                {"row": int(i), "ours": float(ours[i]), "tradingview": float(theirs[i])} for i in idx]
        res["checks"][name] = entry

    _cmp("zlema", ind["zlema"].to_numpy(), _num(zcol))
    _cmp("upper", ind["upper"].to_numpy(), _num(upcol))
    _cmp("lower", ind["lower"].to_numpy(), _num(locol))
    if trcol:
        tv_trend = _num(trcol)
        ours_trend = ind["trend"].to_numpy(dtype=float)
        ok = np.isfinite(ours_trend) & np.isfinite(tv_trend)
        bad = ok & (np.round(ours_trend) != np.round(tv_trend))
        entry = {"available": True, "compared": int(ok.sum()), "mismatches": int(bad.sum())}
        if bad.any():
            idx = np.flatnonzero(bad)[:5]
            entry["first_mismatches"] = [
                {"row": int(i), "ours": int(ours_trend[i]), "tradingview": float(tv_trend[i])} for i in idx]
        res["checks"]["trend"] = entry
    else:
        res["checks"]["trend"] = {"available": False}
    if bfcol:
        tv_bf = _num(bfcol)
        ours_bf = ind["bull_flip"].to_numpy(dtype=float)
        ok = np.isfinite(tv_bf)
        bad = ok & ((tv_bf > 0.5) != (ours_bf > 0.5))
        res["checks"]["bull_flip"] = {"available": True, "compared": int(ok.sum()),
                                      "mismatches": int(bad.sum())}
    if sfcol:
        tv_sf = _num(sfcol)
        ours_sf = ind["bear_flip"].to_numpy(dtype=float)
        ok = np.isfinite(tv_sf)
        bad = ok & ((tv_sf > 0.5) != (ours_sf > 0.5))
        res["checks"]["bear_flip"] = {"available": True, "compared": int(ok.sum()),
                                      "mismatches": int(bad.sum())}

    mism = sum(int(v.get("mismatches", 0)) + int(v.get("na_mismatches", 0))
               for v in res["checks"].values() if v.get("available"))
    compared = sum(int(v.get("compared", 0)) for v in res["checks"].values() if v.get("available"))
    res["compared"] = compared
    res["mismatches"] = mism
    res["match"] = compared > 0 and mism == 0
    if verbose:
        print(f"Rows in CSV: {res['rows']}  compared: {compared}  mismatches: {mism}")
        for name, c in res["checks"].items():
            if not c.get("available"):
                print(f"  {name:10s}: column not found in CSV (skipped)")
            elif "mismatches" in c:
                print(f"  {name:10s}: compared={c['compared']} mismatches={c['mismatches']} "
                      f"max_abs_diff={c.get('max_abs_diff', c.get('na_mismatches', 0))}")
            else:
                print(f"  {name:10s}: {c.get('note', '')}")
        print("RESULT:", "MATCH" if res["match"] else "MISMATCH or not enough columns")
    return res


if __name__ == "__main__":
    sys.exit(0 if verify_csv(sys.argv[1])["match"] else 1)

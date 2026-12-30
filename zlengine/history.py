"""Bulk history import from the public Dukascopy candle API.

Dukascopy keeps years of 1-minute candles for XAUUSD, BTCUSD, EURUSD and USDCAD,
plus hourly and daily candles. Data is fetched in resumable buckets (one day of 1m,
one month of 1H, one year of 1D) and stored with source "dukascopy". Deriv stays
the live source. Existing Deriv or Biquote candles are never overwritten.

The import reads the History (years) value of each pair from the config. A pair
with a structural override has its own exec and higher timeframe; every needed
(symbol, timeframe) is imported with the longest years of its pairs and the
training step limits each pair to its own window.

The API returns delta-encoded candles: base prices and a base epoch, then per
candle a bar gap (in units of `shift` ms), price deltas (in units of
`multiplier`) and the volume. See decode().
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone

from . import config as cfgmod
from . import storage

SOURCE = "dukascopy"
API_ROOT = "https://jetta.dukascopy.com/v1/candles"
INSTRUMENTS = {"XAUUSD": "XAU-USD", "BTCUSD": "BTC-USD", "EURUSD": "EUR-USD", "USDCAD": "USD-CAD"}
BASE_TF = {"minute": 60, "hour": 3600, "day": 86400}
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/155.0.0.0 Safari/537.36"),
    "Referer": "https://chart.dukascopy.com",
    "Origin": "https://chart.dukascopy.com",
    "Accept": "application/json",
}


def requirements(cfg: dict, only: list[str] | None = None,
                 symbols: list[str] | None = None) -> dict[tuple[str, int], float]:
    """(symbol, timeframe) -> years of history needed, from the per-pair settings."""
    req: dict[tuple[str, int], float] = {}
    for cid, strat in (cfg.get("strategies") or {}).items():
        if only and cid not in only:
            continue
        for symbol in strat.get("symbols", []):
            if symbols and symbol not in symbols:
                continue
            if symbol not in cfg.get("symbols", {}):
                continue
            eff = cfgmod.effective_strategy(cfg, cid, symbol)
            years = float(eff.get("history_years", 0) or 0)
            if years <= 0:
                continue
            for tf in (int(eff["exec_tf"]), int(eff["htf_tf"])):
                key = (symbol, tf)
                if years > req.get(key, 0.0):
                    req[key] = years
    return req


def base_kind(tf: int) -> str:
    """Smallest Dukascopy bucket source that can be aggregated to tf."""
    if int(tf) % 86400 == 0:
        return "day"
    if int(tf) % 3600 == 0:
        return "hour"
    return "minute"


def buckets(kind: str, start: date, end: date) -> list[tuple[str, date]]:
    """(bucket key, bucket end date) pairs that cover start..end."""
    out: list[tuple[str, date]] = []
    if kind == "minute":
        d = start
        while d <= end:
            out.append((f"minute:{d.isoformat()}", d))
            d += timedelta(days=1)
    elif kind == "hour":
        d = date(start.year, start.month, 1)
        while d <= end:
            nxt = date(d.year + (1 if d.month == 12 else 0), 1 if d.month == 12 else d.month + 1, 1)
            bend = nxt - timedelta(days=1)
            if bend > end:
                break       # the API serves only completed months (HTTP 400 for the current one)
            out.append((f"hour:{d.year}-{d.month:02d}", bend))
            d = nxt
    else:
        for y in range(start.year, end.year + 1):
            bend = date(y, 12, 31)
            if bend > end:
                break       # the API serves only completed years (HTTP 400 for the current one)
            out.append((f"day:{y}", bend))
    return out


def bucket_url(instrument: str, key: str) -> str:
    kind, _, rest = key.partition(":")
    return API_ROOT + "/" + kind + "/" + instrument + "/BID/" + "/".join(str(int(p)) for p in rest.split("-"))


def _decimals(mult: float) -> int:
    return max(0, int(round(-math.log10(mult)))) if 0 < mult < 1 else 0


def decode(payload: dict) -> list[dict]:
    """Decode the delta-encoded candle JSON into candles, ascending by epoch."""
    times = payload.get("times") or []
    if not times:
        return []
    mult = float(payload["multiplier"])
    shift = int(payload["shift"]) // 1000
    epoch = int(payload["timestamp"]) // 1000
    o = round(float(payload["open"]) / mult)
    h = round(float(payload["high"]) / mult)
    l = round(float(payload["low"]) / mult)
    c = round(float(payload["close"]) / mult)
    dec = _decimals(mult) + 1
    opens, highs, lows, closes = (payload["opens"], payload["highs"], payload["lows"], payload["closes"])
    rows: list[dict] = []
    for i in range(len(times)):
        epoch += int(times[i]) * shift
        o += int(opens[i])
        h += int(highs[i])
        l += int(lows[i])
        c += int(closes[i])
        rows.append({
            "epoch": int(epoch),
            "open": round(o * mult, dec),
            "high": round(h * mult, dec),
            "low": round(l * mult, dec),
            "close": round(c * mult, dec),
        })
    return rows


def aggregate(rows: list[dict], base_tf: int, tf: int) -> list[dict]:
    """Resample ascending candles to tf-second bars aligned to the UTC day + tf grid."""
    if not rows or int(base_tf) == int(tf):
        return rows
    tf = int(tf)
    out: list[dict] = []
    cur: dict | None = None
    for r in rows:
        b = (int(r["epoch"]) // tf) * tf
        if cur is None or cur["epoch"] != b:
            if cur is not None:
                out.append(cur)
            cur = {"epoch": b, "open": r["open"], "high": r["high"], "low": r["low"], "close": r["close"]}
        else:
            if r["high"] > cur["high"]:
                cur["high"] = r["high"]
            if r["low"] < cur["low"]:
                cur["low"] = r["low"]
            cur["close"] = r["close"]
    if cur is not None:
        out.append(cur)
    return out


def _fetch(url: str, timeout: float, retries: int, log=None) -> dict | None:
    """Fetch one bucket. Returns the JSON payload, or None when the bucket is empty."""
    last = None
    for attempt in range(max(1, int(retries))):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            last = f"HTTP {exc.code}"
            if exc.code not in (408, 425, 429, 500, 502, 503, 504):
                raise RuntimeError(f"dukascopy {url}: {last}")
        except Exception as exc:  # noqa: BLE001 - timeouts, TLS resets, bad JSON
            last = str(exc) or exc.__class__.__name__
        time.sleep(min(15.0, 1.0 * (2 ** attempt)))
    raise RuntimeError(f"dukascopy request failed ({last}): {url}")


def import_history(conn, cfg: dict, log=print, only: list[str] | None = None,
                   symbols: list[str] | None = None) -> list[dict]:
    """Download and store the history needed by the per-pair History (years) settings.

    The import is resumable: a bucket that is stored is marked in history_fetch
    and skipped on the next run. A failed bucket is not marked, so it is tried
    again next time.
    """
    req = requirements(cfg, only, symbols=symbols)
    if not req:
        log("[history] nothing to do: set History (years) above 0 on the Config tab")
        return []
    hcfg = cfg.get("history") or {}
    workers = max(1, int(hcfg.get("workers", 3)))
    timeout = float(hcfg.get("timeout", 25))
    retries = max(1, int(hcfg.get("retries", 4)))
    today = datetime.now(timezone.utc).date()
    end = today - timedelta(days=1)
    by_symbol: dict[str, list[tuple[int, float]]] = {}
    for (symbol, tf), years in req.items():
        by_symbol.setdefault(symbol, []).append((tf, float(years)))
    summary: list[dict] = []
    for symbol in sorted(by_symbol):
        inst = INSTRUMENTS.get(symbol)
        if not inst:
            log(f"[history] {symbol}: no Dukascopy instrument for this symbol, skipped")
            continue
        items = sorted(by_symbol[symbol])
        groups: dict[str, list[tuple[int, float]]] = {}
        for tf, years in items:
            groups.setdefault(base_kind(tf), []).append((tf, years))
        for kind, group in groups.items():
            base_tf = BASE_TF[kind]
            years = max(y for _, y in group)
            start = min(today - timedelta(days=int(round(y * 365.25)) + 7) for _, y in group)
            done_map = {tf: storage.history_done(conn, symbol, SOURCE, tf) for tf, _ in group}
            jobs: list[tuple[str, list[int]]] = []
            for key, bend in buckets(kind, start, end):
                if bend < start:
                    continue
                need = [tf for tf, _ in group if key not in done_map[tf]]
                if need:
                    jobs.append((key, need))
            names = ", ".join(cfgmod.tf_name(tf) for tf, _ in group)
            log(f"[history] {symbol} {kind} buckets: {len(jobs)} to fetch for {names} "
                f"({start.isoformat()} .. {end.isoformat()}, up to {years:g} years)")
            bars = {tf: 0 for tf, _ in group}
            fetched = 0
            if jobs:
                with cf.ThreadPoolExecutor(max_workers=workers) as ex:
                    futs = {ex.submit(_fetch, bucket_url(inst, key), timeout, retries): (key, need)
                            for key, need in jobs}
                    for fut in cf.as_completed(futs):
                        key, need = futs[fut]
                        try:
                            payload = fut.result()
                        except Exception as exc:  # noqa: BLE001
                            log(f"[history] {symbol} {key}: FAILED {exc} (retried on the next run)")
                            continue
                        rows = decode(payload) if payload else []
                        for tf in need:
                            agg = aggregate(rows, base_tf, tf)
                            storage.upsert_candles(conn, symbol, tf, agg, source=SOURCE, overwrite=False)
                            storage.mark_history_fetch(conn, symbol, SOURCE, key, tf, len(agg))
                            conn.commit()
                            bars[tf] += len(agg)
                        fetched += 1
                        if fetched % 25 == 0 or fetched == len(jobs):
                            log(f"[history] {symbol} {kind}: {fetched}/{len(jobs)} buckets done")
            for tf, _ in group:
                summary.append({"symbol": symbol, "granularity": tf, "tf": cfgmod.tf_name(tf),
                                "buckets": len(jobs), "bars": bars[tf]})
        # end groups
    storage.set_state(conn, "history", {"finished_at": int(time.time()), "items": summary})
    for s in summary:
        log(f"[history] {s['symbol']} {s['tf']}: +{s['bars']} bars from {s['buckets']} new buckets")
    return summary

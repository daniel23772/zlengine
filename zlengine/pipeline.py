"""Pipeline orchestration: collect -> train -> backtest."""
from __future__ import annotations

import os
import time

from . import config as cfgmod
from . import model as mdl
from . import storage
from .backtest import run_symbol_backtest
from .derivatives import DerivClient, fetch_biquote_candles
from .evaluation import compact_report, early_signal_report
from .features import build_frame

MIN_EXEC_BARS = 320
MIN_HTF_BARS = 280


def _strategy_ids(cfg: dict, only: list[str] | None = None) -> list[str]:
    ids = list(cfg["strategies"].keys())
    return [c for c in (only or ids) if c in cfg["strategies"]]


# --------------------------------------------------------------------------- collect

async def _collect_async(conn, cfg: dict, log=print, only: list[str] | None = None,
                       symbols: list[str] | None = None) -> list[dict]:
    cids = _strategy_ids(cfg, only)
    pages_map = cfg.get("collection", {}).get("max_pages", {})
    use_bq = bool(cfg.get("collection", {}).get("biquote_fallback", True))
    now = int(time.time())
    client = DerivClient()
    done: dict[tuple, dict] = {}
    summary: list[dict] = []
    needs_indicator: set[tuple] = set()
    try:
        for cid in cids:
            strat = cfg["strategies"][cid]
            for symbol in strat["symbols"]:
                if symbols and symbol not in symbols:
                    continue
                sym_cfg = cfg["symbols"].get(symbol)
                if not sym_cfg:
                    continue
                # a pair may override timeframes, length and multiplier
                eff = cfgmod.effective_strategy(cfg, cid, symbol)
                exec_tf, htf_tf = int(eff["exec_tf"]), int(eff["htf_tf"])
                for tf in sorted({exec_tf, htf_tf}):
                    key = (symbol, tf)
                    if tf == exec_tf:
                        needs_indicator.add((symbol, tf, int(eff.get("length", 70)),
                                             float(eff.get("mult", 1.2))))
                    if key in done:
                        continue
                    max_pages = int(pages_map.get(str(tf), 4))
                    candles, pages, err = [], 0, None
                    try:
                        candles, pages = await client.fetch_candles(
                            sym_cfg["deriv"], tf, max_pages=max_pages, now=now,
                            stop_at_epoch=storage.oldest_deriv_epoch(conn, symbol, tf))
                    except Exception as exc:  # noqa: BLE001
                        err = str(exc)
                    n_new = storage.upsert_candles(conn, symbol, tf, candles, source="deriv")
                    filled = 0
                    if use_bq and sym_cfg.get("biquote"):
                        # Only the recent tail matters for the biquote gap fill; loading
                        # the whole (possibly imported) history here can exhaust memory.
                        recent = set(storage.load_candles(conn, symbol, tf, limit=2000)["epoch"].tolist())
                        bq = fetch_biquote_candles(sym_cfg["biquote"], tf, now=now)
                        add = [r for r in bq if r["epoch"] not in recent]
                        if add:
                            filled = storage.upsert_candles(conn, symbol, tf, add, source="biquote",
                                                            overwrite=False)
                    total_bars, first_epoch, last_epoch = storage.candle_summary(conn, symbol, tf)
                    entry = {
                        "symbol": symbol, "granularity": tf, "tf": cfgmod.tf_name(tf),
                        "deriv_candles": int(n_new), "pages": int(pages),
                        "biquote_filled": int(filled), "total_bars": int(total_bars),
                        "first_epoch": first_epoch,
                        "last_epoch": last_epoch,
                        "error": err,
                    }
                    done[key] = entry
                    summary.append(entry)
                    if err:
                        log(f"[collect] {symbol:7s} {entry['tf']:>3s} Deriv error: {err}")
                    log(f"[collect] {symbol:7s} {entry['tf']:>3s} deriv={n_new:5d} bars ({pages} pages) "
                        f"biquote_fill={filled:4d} total={total_bars}")
        for symbol, tf, length, mult in sorted(needs_indicator):
            # Only the recent tail is needed for the indicator cache; loading the
            # whole imported history here can exhaust memory on a phone.
            df = storage.load_candles(conn, symbol, tf, limit=20000)
            if len(df) == 0:
                continue
            ind = storage.save_indicator(conn, symbol, tf, df, length=length, mult=mult)
            flips = int(ind["bull_flip"].sum() + ind["bear_flip"].sum())
            log(f"[collect] indicator states saved: {symbol} {cfgmod.tf_name(tf)} "
                f"L={length} x{mult} ({len(ind)} bars, {flips} major flips)")
    finally:
        await client.close()
    storage.set_state(conn, "collect", {"finished_at": int(time.time()), "items": summary})
    return summary


def collect(conn, cfg: dict, log=print, only: list[str] | None = None,
            symbols: list[str] | None = None) -> list[dict]:
    import asyncio
    return asyncio.run(_collect_async(conn, cfg, log=log, only=only, symbols=symbols))


# --------------------------------------------------------------------------- frames / train

def build_frame_for(conn, cfg: dict, config_id: str, symbol: str, eff: dict | None = None,
                    log=print):
    """Feature frame for one pair, using the pair's effective settings."""
    if symbol not in cfg["symbols"]:
        return None
    eff = eff or cfgmod.effective_strategy(cfg, config_id, symbol)
    exec_tf, htf_tf = int(eff["exec_tf"]), int(eff["htf_tf"])
    years = float(eff.get("history_years", 0) or 0)
    cutoff = None
    warm = 8 * int(eff.get("length", 70)) + 60
    if years > 0:
        last_ex = storage.latest_candle_epoch(conn, symbol, exec_tf)
        last_htf = storage.latest_candle_epoch(conn, symbol, htf_tf)
        if last_ex is None or last_htf is None:
            ex_all = storage.load_candles(conn, symbol, exec_tf)
            htf_all = storage.load_candles(conn, symbol, htf_tf)
        else:
            cutoff = int(last_ex - years * cfgmod.SECONDS_PER_YEAR)
            ex_all = storage.load_candles(conn, symbol, exec_tf,
                                          start_epoch=cutoff - warm * exec_tf)
            htf_cutoff = int(last_htf - years * cfgmod.SECONDS_PER_YEAR)
            htf_all = storage.load_candles(conn, symbol, htf_tf,
                                           start_epoch=htf_cutoff - warm * htf_tf)
    else:
        ex_all = storage.load_candles(conn, symbol, exec_tf)
        htf_all = storage.load_candles(conn, symbol, htf_tf)
    if len(ex_all) < MIN_EXEC_BARS or len(htf_all) < MIN_HTF_BARS:
        log(f"[{config_id}] {symbol}: skipped, not enough candles "
            f"(exec={len(ex_all)}/{MIN_EXEC_BARS}, htf={len(htf_all)}/{MIN_HTF_BARS})")
        return None
    # Per-pair training window: the last `history_years` of the pair's candles.
    # A warm-up slice before the window keeps the indicators exact at its start.
    ex, htf = ex_all, htf_all
    if years > 0:
        if cutoff is None:
            cutoff = int(ex_all["epoch"].iloc[-1] - years * cfgmod.SECONDS_PER_YEAR)
        ex = ex_all[ex_all["epoch"] >= cutoff - warm * exec_tf].reset_index(drop=True)
        htf = htf_all[htf_all["epoch"] >= cutoff - warm * htf_tf].reset_index(drop=True)
        if len(ex) < MIN_EXEC_BARS or len(htf) < MIN_HTF_BARS:
            log(f"[{config_id}] {symbol}: skipped, history window too short "
                f"(exec={len(ex)}, htf={len(htf)} for {years:g} years)")
            return None
    feat = build_frame(ex, htf, eff, symbol)
    if cutoff is not None:
        feat = feat[feat["epoch"] >= cutoff].reset_index(drop=True)
    return feat


def build_frames(conn, cfg: dict, config_id: str, log=print, symbols: list[str] | None = None) -> dict:
    """Feature frames per symbol for one strategy configuration (effective settings)."""
    names = symbols if symbols is not None else cfg["strategies"][config_id]["symbols"]
    frames = {}
    for symbol in names:
        feat = build_frame_for(conn, cfg, config_id, symbol, log=log)
        if feat is not None:
            frames[symbol] = feat
    return frames


def train_all(conn, cfg: dict, log=print, only: list[str] | None = None,
              symbols: list[str] | None = None) -> dict:
    """Train one model artifact per model group.

    A group is the general artifact (config id) for pairs that follow the general
    structural settings, or a pair's own artifact (config id + symbol) when that
    pair overrides timeframes, length, multiplier or horizon.
    """
    out: dict = {}
    for cid in _strategy_ids(cfg, only):
        groups = cfgmod.model_groups(cfg, cid)
        if symbols:
            filtered = {}
            for aid, syms in groups.items():
                if any(s in symbols for s in syms):
                    filtered[aid] = list(syms)
            groups = filtered
        if not groups:
            log(f"[train] {cid}: no symbols")
            out[cid] = {"error": "no symbols"}
            continue
        cid_out: dict = {}
        for aid, group_symbols in groups.items():
            eff = cfgmod.effective_strategy(cfg, cid, group_symbols[0])
            frames = build_frames(conn, cfg, cid, log, symbols=group_symbols)
            if not frames:
                log(f"[train] {aid}: no usable data, run collect first")
                cid_out[aid] = {"error": "no data"}
                continue
            artifact, metrics, split, n_rows = mdl.train_strategy(frames, aid, eff, cfg["model"], log=log)
            artifact["artifact_id"] = aid
            artifact["symbols"] = list(frames.keys())
            path = os.path.join(cfgmod.model_dir(), f"{aid}.joblib")
            mdl.save_artifact(artifact, path)
            run_id = storage.save_model_run(conn, aid, artifact, path, metrics, split, mdl.FEATURES, n_rows)
            cid_out[aid] = {"model_run_id": run_id, "backend": artifact["backend"], "metrics": metrics,
                            "split": split, "n_rows": n_rows, "path": path, "symbols": list(frames.keys())}
            log(f"[train] {aid}: saved {path} backend={artifact['backend']} rows={n_rows} "
                f"symbols={','.join(frames.keys())}")
        # remove artifacts of groups that no longer exist (pair reset to general or removed)
        prefix = f"{cid}__"
        for fn in sorted(os.listdir(cfgmod.model_dir())):
            if not fn.endswith(".joblib"):
                continue
            aid = fn[:-7]
            if aid not in groups and (aid == cid or aid.startswith(prefix)):
                try:
                    os.remove(os.path.join(cfgmod.model_dir(), fn))
                    log(f"[train] removed stale artifact {fn}")
                except OSError:
                    pass
        out[cid] = cid_out
    storage.set_state(conn, "train", {"finished_at": int(time.time()), "result": out})
    return out


# --------------------------------------------------------------------------- backtest

def backtest_all(conn, cfg: dict, log=print, only: list[str] | None = None,
                 symbols: list[str] | None = None) -> dict:
    out: dict = {}
    for cid in _strategy_ids(cfg, only):
        strat = cfg["strategies"][cid]
        result: dict = {"symbols": {}}
        for symbol in strat["symbols"]:
            if symbols and symbol not in symbols:
                continue
            if symbol not in cfg["symbols"]:
                continue
            aid = cfgmod.artifact_id(cfg, cid, symbol)
            run = storage.latest_model_run(conn, aid)
            if not run or not os.path.exists(run["path"]):
                log(f"[backtest] {cid}/{symbol}: no model for '{aid}', run train first")
                result["symbols"][symbol] = {"error": "no model"}
                continue
            artifact = mdl.load_artifact(run["path"])
            eff = cfgmod.effective_strategy(cfg, cid, symbol)
            feat = build_frame_for(conn, cfg, cid, symbol, eff=eff, log=log)
            if feat is None:
                result["symbols"][symbol] = {"error": "no data"}
                continue
            oos_start = int(artifact["split"]["val_end"]) + 1
            probs = mdl.predict(artifact, feat, "holdout")
            cost = float(cfg["symbols"][symbol].get("cost", 0.0))
            bt = run_symbol_backtest(feat, probs, eff, cost, oos_start)
            es = early_signal_report(feat, probs, eff, start_epoch=oos_start)
            trades = {"zerolag": bt["baseline"]["trades"], "ml": bt["ml"]["trades"]}
            eff_settings = {k: eff[k] for k in cfgmod.OVERRIDABLE_FIELDS if k in eff}
            results_json = {
                "baseline": {k: v for k, v in bt["baseline"].items() if k != "trades"},
                "ml": {k: v for k, v in bt["ml"].items() if k != "trades"},
                "early_signals": es,
                "oos_start": oos_start,
                "oos_end": bt["end_epoch"],
                "cost": cost,
                "model_run_id": run["id"],
                "artifact_id": aid,
                "effective": eff_settings,
                "overridden": sorted(cfgmod.pair_override(strat, symbol).keys()),
            }
            bid = storage.save_backtest(conn, cid, symbol, oos_start, bt["end_epoch"],
                                        {"cost": cost, "strategy": eff_settings,
                                         "model_run_id": run["id"], "artifact_id": aid},
                                        results_json, trades, artifact_id=aid)
            b, m = bt["baseline"]["metrics"], bt["ml"]["metrics"]
            result["symbols"][symbol] = {
                "backtest_id": bid, "baseline": b, "ml": m, "early": compact_report(es),
                "oos_start": oos_start, "oos_end": bt["end_epoch"], "artifact_id": aid,
            }
            custom = " custom" if results_json["overridden"] else ""
            log(f"[backtest] {cid}/{symbol}{custom} OOS {oos_start}..{bt['end_epoch']} | "
                f"ZeroLag: {b['trades']} trades {b['total_r']:.2f}R win {b['win_rate']} | "
                f"ML: {m['trades']} trades {m['total_r']:.2f}R win {m['win_rate']} "
                f"early={m['early_trades']}")
        out[cid] = result
    storage.set_state(conn, "backtest", {"finished_at": int(time.time()), "result": out})
    return out


def run_all(conn, cfg: dict, log=print, only: list[str] | None = None,
            symbols: list[str] | None = None) -> dict:
    log("=== stage 1/3: collect ===")
    c = collect(conn, cfg, log=log, only=only, symbols=symbols)
    log("=== stage 2/3: train ===")
    t = train_all(conn, cfg, log=log, only=only, symbols=symbols)
    log("=== stage 3/3: backtest ===")
    b = backtest_all(conn, cfg, log=log, only=only, symbols=symbols)
    return {"collect": c, "train": t, "backtest": b}

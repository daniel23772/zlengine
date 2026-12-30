"""FastAPI backend for the monitoring / configuration / evaluation app."""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import traceback

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, alerts, config as cfgmod, pipeline, storage
from . import model as mdl
from .features import build_frame
from .forward import ForwardRunner, resolve_pending

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(HERE, "static")
STATIC_INDEX = os.path.join(STATIC_DIR, "index.html")
STATIC_GUIDE = os.path.join(STATIC_DIR, "guide.html")

app = FastAPI(title="Zero Lag ML engine", version=__version__)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.RLock()
_FWD: dict = {"runner": None, "thread": None}


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float):
        return None if (o != o or o in (float("inf"), float("-inf"))) else o
    return o


def _json(payload) -> JSONResponse:
    return JSONResponse(_clean(payload))


def _log_to(job_name: str):
    def log(msg: str):
        line = time.strftime("%H:%M:%S ") + str(msg)
        print(line, flush=True)
        with _JOBS_LOCK:
            job = _JOBS.setdefault(job_name, {"name": job_name})
            job.setdefault("log", [])
            job["log"] = (job["log"] + [line])[-80:]
    return log


def _set_job(name: str, **kw) -> None:
    with _JOBS_LOCK:
        job = _JOBS.setdefault(name, {"name": name})
        job.update(kw)


def _job_worker(name: str, duration: int | None = None, configs: list[str] | None = None,
                symbols: list[str] | None = None) -> None:
    conn = None
    try:
        conn = storage.open_db()
        cfg = cfgmod.load_config(conn)
        log = _log_to(name)
        if name == "collect":
            pipeline.collect(conn, cfg, log=log, only=configs, symbols=symbols)
        elif name == "train":
            pipeline.train_all(conn, cfg, log=log, only=configs, symbols=symbols)
        elif name == "backtest":
            pipeline.backtest_all(conn, cfg, log=log, only=configs, symbols=symbols)
        elif name == "run-all":
            pipeline.run_all(conn, cfg, log=log, only=configs, symbols=symbols)
        elif name == "history":
            from . import history as histmod
            histmod.import_history(conn, cfg, log=log, only=configs, symbols=symbols)
        elif name == "forward":
            runner = ForwardRunner(cfg, duration=duration, config_ids=configs, log=log)
            _FWD["runner"] = runner
            asyncio.run(runner.run())
            _FWD["runner"] = None
        elif name == "resolve":
            n = 0
            for cid in cfg["strategies"]:
                for sym in cfg["strategies"][cid]["symbols"]:
                    n += resolve_pending(conn, cfg, cid, sym)
            log(f"[resolve] resolved {n} pending predictions")
        else:
            raise ValueError(f"unknown job {name}")
        _set_job(name, status="done", finished_at=int(time.time()))
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        _set_job(name, status="error", finished_at=int(time.time()), error=str(exc))
        _log_to(name)(f"[{name}] FAILED: {exc}")
    finally:
        if conn is not None:
            conn.close()
        if name == "forward":
            _set_job(name, status="done" if _JOBS.get(name, {}).get("status") != "error" else "error")
            _FWD["runner"] = None


def _running_job() -> str | None:
    with _JOBS_LOCK:
        for name, job in _JOBS.items():
            if job.get("status") == "running":
                return name
    return None


def start_job(name: str, duration: int | None = None, configs: list[str] | None = None,
              symbols: list[str] | None = None) -> dict:
    if name not in ("collect", "train", "backtest", "run-all", "history", "forward", "resolve"):
        raise HTTPException(status_code=404, detail=f"unknown job {name}")
    current = _running_job()
    if current:
        raise HTTPException(status_code=409, detail=f"job '{current}' is already running")
    _set_job(name, status="running", started_at=int(time.time()), finished_at=None, error=None, log=[])
    t = threading.Thread(target=_job_worker, args=(name, duration, configs, symbols), daemon=True)
    if name == "forward":
        _FWD["thread"] = t
    t.start()
    return {"name": name, "status": "running"}


# --------------------------------------------------------------------------- pages

@app.get("/")
def index():
    if not os.path.exists(STATIC_INDEX):
        raise HTTPException(status_code=404, detail="dashboard not found")
    return FileResponse(STATIC_INDEX, media_type="text/html")


@app.get("/guide")
def guide():
    if not os.path.exists(STATIC_GUIDE):
        raise HTTPException(status_code=404, detail="guide not found")
    return FileResponse(STATIC_GUIDE, media_type="text/html")


# --------------------------------------------------------------------------- status / config

def _predictions(conn, config_id: str | None, symbol: str | None, limit: int,
                 signals_only: bool) -> list[dict]:
    sql = ("SELECT id, config_id, symbol, epoch, price, zl_trend, htf_trend, direction, prob, "
           "threshold, signal, status, outcome_json, created_at FROM predictions WHERE 1=1")
    params: list = []
    if config_id:
        sql += " AND config_id=?"
        params.append(config_id)
    if symbol:
        sql += " AND symbol=?"
        params.append(symbol)
    if signals_only:
        sql += " AND signal=1"
    sql += " ORDER BY epoch DESC, id ASC LIMIT ?"
    params.append(int(limit))
    cols = ["id", "config_id", "symbol", "epoch", "price", "zl_trend", "htf_trend", "direction",
            "prob", "threshold", "signal", "status", "outcome_json", "created_at"]
    out = []
    for r in conn.execute(sql, params).fetchall():
        d = dict(zip(cols, r))
        d["signal"] = bool(d["signal"])
        oc = d.pop("outcome_json")
        d["outcome"] = json.loads(oc) if oc else None
        out.append(d)
    return out


@app.get("/api/status")
def api_status():
    conn = storage.open_db()
    try:
        cfg = cfgmod.load_config(conn)
        counts = storage.candle_counts(conn)
        for c in counts:
            c["tf"] = cfgmod.tf_name(c["granularity"])
        models = {}
        expected_models = 0
        for cid in cfg["strategies"]:
            groups = cfgmod.model_groups(cfg, cid)
            expected_models += len(groups)
            for aid in groups:
                run = storage.latest_model_run(conn, aid)
                if run:
                    run.pop("path", None)
                    models[aid] = run
        fwd = storage.get_state(conn, "forward") or {}
        pred_rows = dict(conn.execute("SELECT status, COUNT(*) FROM predictions GROUP BY status").fetchall())
        sig = conn.execute(
            "SELECT COUNT(*) total, SUM(CASE WHEN status='resolved' THEN 1 ELSE 0 END), "
            "SUM(CASE WHEN status='resolved' AND json_extract(outcome_json,'$.confirmed')=1 THEN 1 ELSE 0 END) "
            "FROM predictions WHERE signal=1").fetchone()
        backtests = []
        for b in storage.latest_backtests(conn):
            res = b["results"]
            backtests.append({
                "id": b["id"], "config_id": b["config_id"], "symbol": b["symbol"],
                "created_at": b["created_at"], "oos_start": b["start_epoch"], "oos_end": b["end_epoch"],
                "artifact_id": b.get("artifact_id") or res.get("artifact_id"),
                "overridden": res.get("overridden", []),
                "baseline": res.get("baseline", {}).get("metrics"),
                "ml": res.get("ml", {}).get("metrics"),
                "early": res.get("early_signals"),
            })
        with _JOBS_LOCK:
            jobs = {k: {kk: vv for kk, vv in v.items() if kk != "log"} for k, v in _JOBS.items()}
            running = _running_job()
        return _json({
            "version": __version__, "time": int(time.time()), "backend": mdl.backend_name(),
            "data": counts, "models": models, "expected_models": expected_models,
            "forward": fwd, "jobs": jobs, "running_job": running,
            "predictions": {
                "pending": int(pred_rows.get("pending", 0)), "resolved": int(pred_rows.get("resolved", 0)),
                "signals": int(sig[0] or 0), "signals_resolved": int(sig[1] or 0),
                "signals_confirmed": int(sig[2] or 0),
            },
            "recent": _predictions(conn, None, None, 30, False),
            "alerts": storage.get_alerts(conn, 30),
            "backtests": backtests,
            "strategies": {cid: {**{k: s.get(k) for k in ("label", "symbols", "exec_tf", "htf_tf",
                                                         "horizon", "entry_threshold", "exhaust_threshold")},
                                 "overrides": {sym: cfgmod.pair_override(s, sym) for sym in s.get("symbols", [])
                                               if cfgmod.pair_override(s, sym)}}
                           for cid, s in cfg["strategies"].items()},
        })
    finally:
        conn.close()


@app.get("/api/config")
def api_get_config():
    conn = storage.open_db()
    try:
        return _json(cfgmod.load_config(conn))
    finally:
        conn.close()


def _num(v, kind, name):
    try:
        x = kind(v)
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"{name} must be a number")
    if kind is int and float(v) != x:
        raise HTTPException(status_code=400, detail=f"{name} must be an integer")
    if kind is float and x != x:
        raise HTTPException(status_code=400, detail=f"{name} is invalid")
    return x


def _validate_overrides(cfg: dict, cid: str, raw) -> dict:
    """Validate a complete pair-override map for one strategy.

    The map replaces the strategy's overrides: a symbol that is absent (or null)
    follows the general settings again. An empty field value removes that single
    override field.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise HTTPException(status_code=400, detail=f"{cid}.overrides must be an object")
    strat = cfg["strategies"][cid]
    int_fields = ("exec_tf", "htf_tf", "length", "horizon")
    float_fields = ("mult", "entry_threshold", "exhaust_threshold", "history_years")
    out: dict = {}
    for symbol, fields in raw.items():
        if symbol not in cfg["symbols"]:
            raise HTTPException(status_code=400, detail=f"{cid}: unknown symbol {symbol} in overrides")
        if fields is None or fields == {}:
            continue
        if not isinstance(fields, dict):
            raise HTTPException(status_code=400, detail=f"{cid}/{symbol}: override must be an object")
        clean: dict = {}
        for key, val in fields.items():
            if key not in cfgmod.OVERRIDABLE_FIELDS:
                raise HTTPException(status_code=400, detail=f"{cid}/{symbol}: '{key}' cannot be set per pair")
            if val is None:
                continue
            clean[key] = _num(val, int if key in int_fields else float, f"{cid}/{symbol}.{key}")
        if clean:
            out[symbol] = clean
    saved = strat.get("overrides")
    strat["overrides"] = out
    try:
        for symbol in strat.get("symbols", []):
            name = f"{cid}/{symbol}" + (" (pair override)" if symbol in out else "")
            eff = cfgmod.effective_strategy(cfg, cid, symbol)
            for key in int_fields:
                if eff[key] < 1:
                    raise HTTPException(status_code=400, detail=f"{name}: {key} must be at least 1")
            for key in ("mult", "entry_threshold", "exhaust_threshold"):
                if not (eff[key] > 0):
                    raise HTTPException(status_code=400, detail=f"{name}: {key} must be greater than 0")
            if not (0 <= eff["history_years"] <= 50):
                raise HTTPException(status_code=400, detail=f"{name}: history_years must be between 0 and 50")
            if not (0 < eff["entry_threshold"] < 1 and 0 < eff["exhaust_threshold"] < 1):
                raise HTTPException(status_code=400, detail=f"{name}: thresholds must be between 0 and 1")
            if eff["htf_tf"] < eff["exec_tf"] or eff["htf_tf"] % eff["exec_tf"] != 0:
                raise HTTPException(status_code=400, detail=f"{name}: higher timeframe must be a multiple of execution timeframe")
    except HTTPException:
        strat["overrides"] = saved
        raise
    return out


@app.put("/api/config")
def api_put_config(body: dict):
    conn = storage.open_db()
    try:
        cfg = cfgmod.load_config(conn)
        if "symbols" in body:
            for sym, sc in body["symbols"].items():
                if sym not in cfg["symbols"]:
                    raise HTTPException(status_code=400, detail=f"unknown symbol {sym}")
                if "cost" in sc:
                    cfg["symbols"][sym]["cost"] = max(0.0, _num(sc["cost"], float, f"{sym}.cost"))
        if "strategies" in body:
            for cid, st in body["strategies"].items():
                if cid not in cfg["strategies"]:
                    raise HTTPException(status_code=400, detail=f"unknown strategy {cid}")
                cur = cfg["strategies"][cid]
                for key, kind in (("exec_tf", int), ("htf_tf", int), ("length", int), ("horizon", int)):
                    if key in st:
                        cur[key] = max(1, _num(st[key], kind, f"{cid}.{key}"))
                for key in ("mult", "entry_threshold", "exhaust_threshold", "history_years"):
                    if key in st:
                        cur[key] = _num(st[key], float, f"{cid}.{key}")
                if not (0 <= cur["history_years"] <= 50):
                    raise HTTPException(status_code=400, detail=f"{cid}.history_years must be between 0 and 50")
                if not (0 < cur["entry_threshold"] < 1 and 0 < cur["exhaust_threshold"] < 1):
                    raise HTTPException(status_code=400, detail=f"{cid}: thresholds must be between 0 and 1")
                if cur["htf_tf"] < cur["exec_tf"] or cur["htf_tf"] % cur["exec_tf"] != 0:
                    raise HTTPException(status_code=400, detail=f"{cid}: higher timeframe must be a multiple of execution timeframe")
                if "symbols" in st and isinstance(st["symbols"], list):
                    cur["symbols"] = [s for s in st["symbols"] if s in cfg["symbols"]]
                if "overrides" in st:
                    cur["overrides"] = _validate_overrides(cfg, cid, st["overrides"])
        if "model" in body:
            for key, kind in (("n_estimators", int), ("num_leaves", int), ("min_child_samples", int),
                              ("random_state", int), ("learning_rate", float), ("subsample", float),
                              ("colsample", float), ("reg_lambda", float), ("train_frac", float),
                              ("val_frac", float)):
                if key in body["model"]:
                    cfg["model"][key] = _num(body["model"][key], kind, f"model.{key}")
            m = cfg["model"]
            for key in ("n_estimators", "num_leaves", "min_child_samples"):
                if int(m[key]) < (2 if key == "num_leaves" else 1):
                    raise HTTPException(status_code=400, detail=f"model.{key} is too small")
            for key in ("learning_rate", "train_frac", "val_frac"):
                if not (0 < float(m[key]) < 1):
                    raise HTTPException(status_code=400, detail=f"model.{key} must be between 0 and 1")
            if float(m["train_frac"]) + float(m["val_frac"]) >= 1:
                raise HTTPException(status_code=400, detail="model.train_frac + val_frac must be less than 1")
            for key in ("subsample", "colsample"):
                if not (0 < float(m[key]) <= 1):
                    raise HTTPException(status_code=400, detail=f"model.{key} must be between 0 and 1")
        if "alerts" in body:
            if not isinstance(body["alerts"], dict):
                raise HTTPException(status_code=400, detail="alerts must be an object")
            if "push_url" in body["alerts"]:
                url = str(body["alerts"]["push_url"] or "").strip()
                if url and (not url.startswith(("http://", "https://")) or len(url) < 12):
                    raise HTTPException(status_code=400, detail="alerts.push_url must start with http:// or https://")
                cfg["alerts"]["push_url"] = url
            if "repeat_minutes" in body["alerts"]:
                repeat = _num(body["alerts"]["repeat_minutes"], float, "alerts.repeat_minutes")
                if not (0 <= repeat <= 1440):
                    raise HTTPException(status_code=400, detail="alerts.repeat_minutes must be between 0 and 1440")
                cfg["alerts"]["repeat_minutes"] = repeat
        cfgmod.save_config(conn, cfg)
        storage.set_state(conn, "config_updated", {"at": int(time.time())})
        return _json(cfg)
    finally:
        conn.close()


# --------------------------------------------------------------------------- jobs

@app.get("/api/jobs")
def api_jobs():
    with _JOBS_LOCK:
        jobs = {k: dict(v) for k, v in _JOBS.items()}
    return _json({"jobs": jobs, "running": _running_job()})


@app.post("/api/jobs/{name}")
def api_start_job(name: str, duration: int | None = Query(default=None, ge=1, le=60 * 60 * 24),
                  configs: str | None = Query(default=None),
                  symbols: str | None = Query(default=None)):
    cids = [c.strip() for c in configs.split(",") if c.strip()] if configs else None
    syms = [s.strip() for s in symbols.split(",") if s.strip()] if symbols else None
    return _json(start_job(name, duration=duration, configs=cids, symbols=syms))


@app.post("/api/forward/stop")
def api_stop_forward():
    runner: ForwardRunner | None = _FWD.get("runner")
    if runner is None:
        raise HTTPException(status_code=409, detail="forward runner is not active")
    runner.stop()
    return _json({"status": "stopping"})


# --------------------------------------------------------------------------- alerts

@app.get("/api/alerts")
def api_alerts(limit: int = Query(default=30, ge=1, le=50)):
    conn = storage.open_db()
    try:
        cfg = cfgmod.load_config(conn)
        repeat_s = max(0.0, float((cfg.get("alerts") or {}).get("repeat_minutes", 5)) * 60.0)
        return _json({"alerts": storage.get_alerts(conn, limit), "repeat_seconds": repeat_s})
    finally:
        conn.close()


@app.post("/api/alerts/test")
def api_alert_test():
    """Add a test alert to the feed and, when a push URL is set, send it."""
    conn = storage.open_db()
    try:
        cfg = cfgmod.load_config(conn)
        url = str((cfg.get("alerts") or {}).get("push_url") or "").strip()
        alert = alerts.build_alert("test", "test", "TEST", int(time.time()), None, 0.75, 0.60)
        saved = storage.add_alert(conn, alert)
        pushed, err = False, None
        if url:
            try:
                alerts.push_alert(url, saved)
                pushed = True
            except Exception as exc:  # noqa: BLE001
                err = str(exc)
        return _json({"alert": saved, "pushed": pushed, "push_url_set": bool(url), "error": err})
    finally:
        conn.close()


# --------------------------------------------------------------------------- evaluation

@app.get("/api/evaluation")
def api_evaluation():
    conn = storage.open_db()
    try:
        cfg = cfgmod.load_config(conn)
        out = {}
        backtests = storage.latest_backtests(conn)
        for cid in cfg["strategies"]:
            groups = cfgmod.model_groups(cfg, cid)
            allowed = set(cfg["strategies"][cid].get("symbols", []))
            body = {"model": None, "symbols": {}, "pair_models": {}}
            if cid in groups:
                run = storage.latest_model_run(conn, cid)
                if run:
                    run.pop("path", None)
                    body["model"] = run
            for aid in groups:
                if aid == cid:
                    continue
                run = storage.latest_model_run(conn, aid)
                if run:
                    run.pop("path", None)
                    body["pair_models"][aid] = run
            for b in backtests:
                if b["config_id"] != cid:
                    continue
                sym = b["symbol"]
                if sym not in allowed:
                    continue
                res = b["results"]
                eff = cfgmod.effective_strategy(cfg, cid, sym)
                aid = res.get("artifact_id") or b.get("artifact_id") or cfgmod.artifact_id(cfg, cid, sym)
                body["symbols"][sym] = {
                    "backtest_id": b["id"], "created_at": b["created_at"],
                    "oos_start": b["start_epoch"], "oos_end": b["end_epoch"],
                    "baseline": res.get("baseline", {}), "ml": res.get("ml", {}),
                    "early_signals": res.get("early_signals", {}),
                    "cost": res.get("cost"),
                    "artifact_id": aid,
                    "effective": {k: eff[k] for k in cfgmod.OVERRIDABLE_FIELDS if k in eff},
                    "overridden": sorted(cfgmod.pair_override(cfg["strategies"][cid], sym).keys()),
                    "pair_model": body["pair_models"].get(aid),
                    "override_active": aid != cid,
                }
            out[cid] = body
        return _json(out)
    finally:
        conn.close()


@app.get("/api/predictions")
def api_predictions(config_id: str | None = None, symbol: str | None = None,
                    limit: int = Query(default=100, ge=1, le=2000), signals_only: bool = False):
    conn = storage.open_db()
    try:
        return _json(_predictions(conn, config_id, symbol, limit, signals_only))
    finally:
        conn.close()


@app.get("/api/trades")
def api_trades(backtest_id: int, strategy: str = "ml"):
    conn = storage.open_db()
    try:
        rows = conn.execute(
            "SELECT side, entry_epoch, entry_price, exit_epoch, exit_price, reason, pnl_price, "
            "r_multiple, bars_held, early, prob FROM trades WHERE backtest_id=? AND strategy=? "
            "ORDER BY entry_epoch", (int(backtest_id), strategy)).fetchall()
        cols = ["side", "entry_epoch", "entry_price", "exit_epoch", "exit_price", "reason",
                "pnl_price", "r_multiple", "bars_held", "early", "prob"]
        return _json([dict(zip(cols, r)) for r in rows])
    finally:
        conn.close()


@app.get("/api/chart")
def api_chart(config_id: str, symbol: str, limit: int = Query(default=240, ge=30, le=1500)):
    """Recent bars with Zero Lag states and final-model probabilities."""
    conn = storage.open_db()
    try:
        cfg = cfgmod.load_config(conn)
        strat = cfg["strategies"].get(config_id)
        if not strat:
            raise HTTPException(status_code=404, detail="unknown strategy")
        if symbol not in cfg["symbols"]:
            raise HTTPException(status_code=404, detail="unknown symbol")
        aid = cfgmod.artifact_id(cfg, config_id, symbol)
        run = storage.latest_model_run(conn, aid)
        if not run or not os.path.exists(run["path"]):
            raise HTTPException(status_code=404, detail=f"no model for {aid}: run train first")
        artifact = mdl.load_artifact(run["path"])
        strat = cfgmod.effective_strategy(cfg, config_id, symbol)
        ex = storage.load_candles(conn, symbol, int(strat["exec_tf"]), limit=1000)
        htf = storage.load_candles(conn, symbol, int(strat["htf_tf"]), limit=1000)
        if len(ex) < 320 or len(htf) < 280:
            raise HTTPException(status_code=404, detail="not enough candles")
        feat = build_frame(ex, htf, strat, symbol)
        probs = mdl.predict(artifact, feat, "final")
        tail = feat.tail(int(limit)).copy()
        tail_probs = probs.tail(int(limit)).copy()
        bars = []
        for i, (_, r) in enumerate(tail.iterrows()):
            p = tail_probs.iloc[i]
            bars.append({
                "epoch": int(r["epoch"]), "open": r["open"], "high": r["high"], "low": r["low"],
                "close": r["close"],
                "zlema": None if r["zlema"] != r["zlema"] else round(float(r["zlema"]), 8),
                "upper": None if r["upper"] != r["upper"] else round(float(r["upper"]), 8),
                "lower": None if r["lower"] != r["lower"] else round(float(r["lower"]), 8),
                "trend": int(r["trend"]), "htf_trend": int(r["htf_trend"]) if r["htf_trend"] == r["htf_trend"] else 0,
                "bull_flip": bool(r["bull_flip"]), "bear_flip": bool(r["bear_flip"]),
                "prob_up_early": None if p["prob_up_early"] != p["prob_up_early"] else round(float(p["prob_up_early"]), 4),
                "prob_down_early": None if p["prob_down_early"] != p["prob_down_early"] else round(float(p["prob_down_early"]), 4),
                "prob_up_exhaust": None if p["prob_up_exhaust"] != p["prob_up_exhaust"] else round(float(p["prob_up_exhaust"]), 4),
                "prob_down_exhaust": None if p["prob_down_exhaust"] != p["prob_down_exhaust"] else round(float(p["prob_down_exhaust"]), 4),
            })
        return _json({"config_id": config_id, "symbol": symbol, "artifact_id": aid,
                      "exec_tf": int(strat["exec_tf"]), "htf_tf": int(strat["htf_tf"]),
                      "entry_threshold": float(strat.get("entry_threshold", 0.6)),
                      "exhaust_threshold": float(strat.get("exhaust_threshold", 0.65)),
                      "bars": bars})
    finally:
        conn.close()

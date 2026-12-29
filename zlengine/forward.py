"""Forward testing: live observer that records predictions and resolves their outcomes.

No orders are sent. For each strategy configuration and symbol the runner:
  1. subscribes to execution-timeframe and higher-timeframe candles from Deriv,
  2. when an execution bar closes, computes features with the final models,
  3. stores the early-transition and exhaustion probabilities for both directions,
  4. resolves earlier predictions once their horizon has passed.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import datetime, timezone

from . import alerts
from . import config as cfgmod
from . import model as mdl
from . import storage
from .derivatives import DerivClient
from .evaluation import signal_outcome
from .features import build_frame
from .indicators import zero_lag

MIN_EXEC_BARS = 320
MIN_HTF_BARS = 280


def _iso(epoch) -> str:
    if epoch is None:
        return "-"
    return datetime.fromtimestamp(int(epoch), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def latest_artifact(conn, artifact_id: str):
    run = storage.latest_model_run(conn, artifact_id)
    if not run or not run.get("path") or not os.path.exists(run["path"]):
        return None, None
    return mdl.load_artifact(run["path"]), run


def resolve_pending(conn, cfg: dict, config_id: str, symbol: str,
                    last_closed_epoch: int | None = None) -> int:
    """Resolve pending predictions whose full horizon is now in the candle table."""
    strat = cfgmod.effective_strategy(cfg, config_id, symbol)   # pair overrides win
    exec_tf = int(strat["exec_tf"])
    horizon = int(strat["horizon"])
    pending = storage.pending_predictions(conn, config_id, symbol)
    if not pending:
        return 0
    last_epoch = (int(last_closed_epoch) if last_closed_epoch is not None
                  else storage.latest_candle_epoch(conn, symbol, exec_tf))
    if last_epoch is None:
        return 0
    pending = [p for p in pending if int(p["epoch"]) + horizon * exec_tf <= last_epoch]
    if not pending:
        return 0
    # Load only the bars from the oldest pending prediction onward (plus indicator
    # warm-up). Long imported history must not slow the live observer down.
    warm = (8 * int(strat.get("length", 70)) + 60) * exec_tf
    ex = storage.load_candles(conn, symbol, exec_tf,
                              start_epoch=int(min(int(p["epoch"]) for p in pending)) - warm,
                              end_epoch=last_epoch)
    if len(ex) == 0:
        return 0
    ind = zero_lag(ex, length=int(strat.get("length", 70)), mult=float(strat.get("mult", 1.2)))
    close = ex["close"].to_numpy(dtype=float)
    high = ex["high"].to_numpy(dtype=float)
    low = ex["low"].to_numpy(dtype=float)
    atr = ind["atr"].to_numpy(dtype=float)
    bull_flip = ind["bull_flip"].to_numpy(dtype=bool)
    bear_flip = ind["bear_flip"].to_numpy(dtype=bool)
    index_of = {int(e): i for i, e in enumerate(ex["epoch"].to_numpy())}
    resolved = 0
    for p in pending:
        idx = index_of.get(int(p["epoch"]))
        if idx is None:
            continue
        outcome = signal_outcome(close, high, low, atr, bull_flip, bear_flip, idx,
                                 p["direction"], horizon)
        if outcome is None:
            continue
        outcome["signal_epoch"] = int(p["epoch"])
        storage.resolve_prediction(conn, p["id"], outcome)
        resolved += 1
    return resolved


class ForwardRunner:
    def __init__(self, cfg: dict, duration: int | None = None, config_ids: list[str] | None = None,
                 log=print, conn=None):
        self.cfg = cfg
        self.duration = duration
        self.config_ids = config_ids or list(cfg["strategies"].keys())
        self.log = log
        self.conn = conn or storage.open_db()
        self.artifacts: dict = {}
        self.runs: dict = {}
        self.artifact_mtime: dict = {}
        self.live: dict = {}
        self._stop = False
        self._resubscribed = False
        self._alerted: set = set()
        self.state = {
            "running": False, "started_at": None, "ended_at": None, "symbols": [],
            "evaluations": 0, "resolutions": 0, "reconnects": 0, "last_event": None,
            "last_eval": None, "errors": [], "duration": duration,
        }

    # ------------------------------------------------------------------ helpers
    def pairs(self) -> list[tuple[str, str]]:
        out = []
        for cid in self.config_ids:
            strat = self.cfg["strategies"].get(cid)
            if not strat:
                continue
            for symbol in strat["symbols"]:
                if symbol in self.cfg["symbols"]:
                    out.append((cid, symbol))
        return out

    def _artifact(self, config_id: str, symbol: str):
        """Load the model artifact that this pair uses (general or its own)."""
        aid = cfgmod.artifact_id(self.cfg, config_id, symbol)
        run = storage.latest_model_run(self.conn, aid)
        if not run or not run.get("path") or not os.path.exists(run["path"]):
            return None, None
        mtime = os.path.getmtime(run["path"])
        if aid not in self.artifacts or self.artifact_mtime.get(aid) != mtime:
            self.artifacts[aid] = mdl.load_artifact(run["path"])
            self.artifact_mtime[aid] = mtime
            self.runs[aid] = run
        return self.artifacts[aid], self.runs[aid]

    def _publish(self) -> None:
        storage.set_state(self.conn, "forward", self.state)

    def _emit_alert(self, kind: str, config_id: str, symbol: str, epoch: int, price: float,
                    prob: float | None, threshold: float | None) -> None:
        """Record one alert for the app and push it to the phone when a URL is set."""
        key = (config_id, symbol, int(epoch), kind)
        if key in self._alerted:
            return
        self._alerted.add(key)
        alert = alerts.build_alert(kind, config_id, symbol, epoch, price, prob, threshold)
        url = str((self.cfg.get("alerts") or {}).get("push_url") or "").strip()
        try:
            alerts.record_alert(self.conn, alert, push_url=url)
        except Exception as exc:  # noqa: BLE001 - alerting must never stop the observer
            self._error(f"alert failed: {exc}")
            return
        self.log(f"[alert] {alerts.text(alert)}")

    def _error(self, msg: str) -> None:
        self.state["errors"] = (self.state["errors"] + [msg])[-8:]
        self.log(f"[forward] ERROR {msg}")

    def evaluate_pair(self, config_id: str, symbol: str, eval_epoch: int | None = None) -> bool:
        """Predict with the final model for one closed bar of one pair."""
        artifact, run = self._artifact(config_id, symbol)
        if artifact is None:
            self._error(f"{config_id}/{symbol}: no trained model (run train first)")
            return False
        strat = cfgmod.effective_strategy(self.cfg, config_id, symbol)   # pair overrides win
        exec_tf, htf_tf = int(strat["exec_tf"]), int(strat["htf_tf"])
        # Recent tail only: stored history can be years long (see history.py).
        length = int(strat.get("length", 70))
        n_exec = max(1200, 8 * length + 120)
        ex = storage.load_candles(self.conn, symbol, exec_tf, limit=n_exec)
        htf = storage.load_candles(self.conn, symbol, htf_tf,
                                   limit=max(420, 8 * length + 60) + int(n_exec * exec_tf / htf_tf) + 4)
        if len(ex) < MIN_EXEC_BARS or len(htf) < MIN_HTF_BARS:
            return False
        feat = build_frame(ex, htf, strat, symbol)
        if eval_epoch is not None:
            rows = feat.index[feat["epoch"].to_numpy() == int(eval_epoch)]
            if len(rows) == 0:
                return False
            row = int(rows[0])
        else:
            row = len(feat) - 1
        probs = mdl.predict(artifact, feat.iloc[[row]], "final")
        r = feat.iloc[row]
        if not (abs(float(r["atr"])) > 0 and abs(float(r["zlema"])) > 0):
            return False
        p_up = probs["prob_up_early"].iloc[0]
        p_dn = probs["prob_down_early"].iloc[0]
        p_up_x = probs["prob_up_exhaust"].iloc[0]
        p_dn_x = probs["prob_down_exhaust"].iloc[0]
        if not (p_up == p_up and p_dn == p_dn):  # NaN check
            return False
        entry_thr = float(strat.get("entry_threshold", 0.6))
        exhaust_thr = float(strat.get("exhaust_threshold", 0.65))
        trend = int(r["trend"])
        htf_trend = int(r["htf_trend"]) if r["htf_trend"] == r["htf_trend"] else None
        epoch = int(r["epoch"])
        price = float(r["close"])
        record_all = bool(self.cfg.get("forward", {}).get("record_all_bars", True))
        inserted = 0
        rows_to_add = [
            ("up", float(p_up), entry_thr, bool(trend != 1 and p_up >= entry_thr and htf_trend == 1)),
            ("down", float(p_dn), entry_thr, bool(trend != -1 and p_dn >= entry_thr and htf_trend == -1)),
        ]
        for direction, prob, thr, signal in rows_to_add:
            if not (record_all or signal or prob >= thr * 0.8):
                continue
            if storage.insert_prediction(self.conn, run["id"], config_id, symbol, epoch, price,
                                         trend, htf_trend, direction, prob, thr, signal):
                inserted += 1
                if signal:
                    self._emit_alert(
                        "early_up" if direction == "up" else "early_down",
                        config_id, symbol, epoch, price, prob, thr)
        # exhaustion warnings are logged and alerted; they are not prediction rows
        exhaust_note = []
        if p_up_x == p_up_x and p_up_x >= exhaust_thr and trend == 1:
            exhaust_note.append("exhaust_long")
            self._emit_alert("exhaust_long", config_id, symbol, epoch, price, p_up_x, exhaust_thr)
        if p_dn_x == p_dn_x and p_dn_x >= exhaust_thr and trend == -1:
            exhaust_note.append("exhaust_short")
            self._emit_alert("exhaust_short", config_id, symbol, epoch, price, p_dn_x, exhaust_thr)
        self.state["evaluations"] += 1
        self.state["last_eval"] = {
            "config_id": config_id, "symbol": symbol, "epoch": epoch, "time": _iso(epoch),
            "price": price, "zl_trend": trend, "htf_trend": htf_trend,
            "prob_up_early": None if p_up != p_up else round(float(p_up), 4),
            "prob_down_early": None if p_dn != p_dn else round(float(p_dn), 4),
            "prob_up_exhaust": None if p_up_x != p_up_x else round(float(p_up_x), 4),
            "prob_down_exhaust": None if p_dn_x != p_dn_x else round(float(p_dn_x), 4),
        }
        self.state["last_event"] = int(time.time())
        self.log(f"[forward] {config_id}/{symbol} bar={_iso(epoch)} close={price} zl={trend:+d} "
                 f"htf={htf_trend} p_up={p_up:.3f} p_dn={p_dn:.3f} "
                 f"{'EARLY_UP ' if rows_to_add[0][3] else ''}{'EARLY_DOWN ' if rows_to_add[1][3] else ''}"
                 f"{' '.join(exhaust_note)}".rstrip())
        self._publish()
        return inserted > 0

    def _startup(self) -> None:
        for cid, symbol in self.pairs():
            try:
                self.evaluate_pair(cid, symbol, eval_epoch=None)
                n = resolve_pending(self.conn, self.cfg, cid, symbol)
                self.state["resolutions"] += n
            except Exception as exc:  # noqa: BLE001
                self._error(f"{cid}/{symbol} startup: {exc}")
        self._publish()

    def _on_closed_bar(self, symbol: str, tf: int, bar: dict) -> None:
        storage.upsert_candles(self.conn, symbol, tf, [bar], source="deriv")
        for cid, sym in self.pairs():
            eff = cfgmod.effective_strategy(self.cfg, cid, sym)
            if sym != symbol or int(eff["exec_tf"]) != int(tf):
                continue
            try:
                self.evaluate_pair(cid, symbol, eval_epoch=int(bar["epoch"]))
                n = resolve_pending(self.conn, self.cfg, cid, symbol,
                                    last_closed_epoch=int(bar["epoch"]))
                self.state["resolutions"] += n
            except Exception as exc:  # noqa: BLE001
                self._error(f"{cid}/{symbol} bar {bar['epoch']}: {exc}")
        self._publish()

    def _handle_candle(self, symbol: str, tf: int, c: dict, initial: bool = False) -> None:
        """Track forming/closed bars from the candle subscription; process closed bars."""
        now = time.time()
        raw_epoch = int(c["epoch"])
        if c.get("open_time") is not None:
            epoch = int(c["open_time"])          # live ohlc update: bar open time
        elif initial:
            epoch = raw_epoch                     # snapshot candle: epoch is the bar open time
        else:
            epoch = (raw_epoch // int(tf)) * int(tf)
        bar = {"epoch": epoch, "open": float(c["open"]), "high": float(c["high"]),
               "low": float(c["low"]), "close": float(c["close"])}
        st = self.live.setdefault((symbol, tf), {"forming_epoch": None, "forming": None,
                                                 "last_closed": None})
        if initial:
            if epoch + tf <= now:
                if st["last_closed"] is None or epoch > st["last_closed"]:
                    st["last_closed"] = epoch
                    if self._resubscribed:
                        # catch up on bars that closed while disconnected
                        self._on_closed_bar(symbol, tf, bar)
                    else:
                        storage.upsert_candles(self.conn, symbol, tf, [bar], source="deriv")
            else:
                st["forming_epoch"] = epoch
                st["forming"] = bar
            return
        if st["forming_epoch"] is None:
            if epoch + tf <= now:
                if st["last_closed"] is None or epoch > st["last_closed"]:
                    st["last_closed"] = epoch
                    self._on_closed_bar(symbol, tf, bar)
            else:
                st["forming_epoch"] = epoch
                st["forming"] = bar
        elif epoch == st["forming_epoch"]:
            st["forming"] = bar
        elif epoch > st["forming_epoch"]:
            prev_bar = st["forming"]
            prev_epoch = st["forming_epoch"]
            st["forming_epoch"] = epoch
            st["forming"] = bar
            if prev_bar is not None and (st["last_closed"] is None or prev_epoch > st["last_closed"]):
                st["last_closed"] = prev_epoch
                self._on_closed_bar(symbol, tf, prev_bar)

    # ------------------------------------------------------------------ main loop
    def stop(self) -> None:
        self._stop = True

    def _pair_tfs(self) -> list[tuple[str, int]]:
        tfs = set()
        for cid, symbol in self.pairs():
            eff = cfgmod.effective_strategy(self.cfg, cid, symbol)
            tfs.add((symbol, int(eff["exec_tf"])))
            tfs.add((symbol, int(eff["htf_tf"])))
        return sorted(tfs)

    async def run(self) -> dict:
        self.state.update({"running": True, "started_at": int(time.time()), "ended_at": None,
                           "errors": [], "evaluations": 0, "resolutions": 0, "reconnects": 0,
                           "symbols": [f"{c}:{s}" for c, s in self.pairs()]})
        self._publish()
        client = DerivClient()
        deadline = time.monotonic() + self.duration if self.duration else None
        backoff = 2.0
        started_once = False
        try:
            while not self._stop:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                try:
                    await client.connect()
                    self.log(f"[forward] connected ({client.url}); observing {len(self.pairs())} pairs")
                    self.state["errors"] = []   # the stream is healthy again
                    self._resubscribed = started_once
                    subs: dict[int, tuple[str, int]] = {}
                    self.live.clear()
                    for symbol, tf in self._pair_tfs():
                        deriv_symbol = self.cfg["symbols"][symbol]["deriv"]
                        client._rid += 1
                        req = {"ticks_history": deriv_symbol, "style": "candles",
                               "granularity": int(tf), "subscribe": 1, "count": 2,
                               "end": "latest", "req_id": client._rid}
                        await client.ws.send(json.dumps(req))
                        subs[client._rid] = (symbol, int(tf))
                    if not started_once:
                        started_once = True
                        self._startup()
                    backoff = 2.0
                    while not self._stop:
                        wait = 1.0
                        if deadline is not None:
                            left = deadline - time.monotonic()
                            if left <= 0:
                                break
                            wait = min(1.0, max(0.05, left))
                        try:
                            raw = await asyncio.wait_for(client.ws.recv(), wait)
                        except asyncio.TimeoutError:
                            continue
                        msg = json.loads(raw)
                        if msg.get("error"):
                            self._error(f"Deriv: {msg['error']}")
                            continue
                        sym_tf = subs.get(msg.get("req_id"))
                        if not sym_tf:
                            continue
                        symbol, tf = sym_tf
                        mtype = msg.get("msg_type")
                        if mtype == "candles":
                            for c in (msg.get("candles") or []):
                                self._handle_candle(symbol, tf, c, initial=True)
                        elif mtype == "ohlc" and msg.get("ohlc"):
                            self._handle_candle(symbol, tf, msg["ohlc"], initial=False)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - reconnect on any stream failure
                    if self._stop:
                        break
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    self.state["reconnects"] = int(self.state.get("reconnects", 0)) + 1
                    self._error(f"connection lost ({type(exc).__name__}: {exc}); reconnecting in {backoff:.0f}s")
                    try:
                        await client.close()
                    except Exception:  # noqa: BLE001
                        pass
                    self._publish()
                    await asyncio.sleep(backoff)
                    backoff = min(30.0, backoff * 2)
        finally:
            try:
                await client.close()
            except Exception:  # noqa: BLE001
                pass
            self.state["running"] = False
            self.state["ended_at"] = int(time.time())
            self._publish()
            self.log(f"[forward] stopped: evaluations={self.state['evaluations']} "
                     f"resolutions={self.state['resolutions']} reconnects={self.state['reconnects']}")
        return self.state


def run_forward(cfg: dict, duration: int | None = None, config_ids: list[str] | None = None,
                log=print) -> dict:
    runner = ForwardRunner(cfg, duration=duration, config_ids=config_ids, log=log)
    try:
        return asyncio.run(runner.run())
    except KeyboardInterrupt:
        runner.stop()
        return runner.state

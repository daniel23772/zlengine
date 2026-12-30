"""SQLite persistence: candles, indicator states, models, predictions, backtests."""
from __future__ import annotations

import json
import sqlite3
import time

import numpy as np
import pandas as pd

from . import config as cfgmod
from .indicators import INDICATOR_COLUMNS, zero_lag

SCHEMA = """
CREATE TABLE IF NOT EXISTS candles (
    symbol TEXT NOT NULL,
    granularity INTEGER NOT NULL,
    epoch INTEGER NOT NULL,
    open REAL, high REAL, low REAL, close REAL,
    source TEXT NOT NULL DEFAULT 'deriv',
    PRIMARY KEY (symbol, granularity, epoch)
);
CREATE TABLE IF NOT EXISTS indicator (
    symbol TEXT NOT NULL,
    granularity INTEGER NOT NULL,
    epoch INTEGER NOT NULL,
    zlema REAL, atr REAL, volatility REAL, upper REAL, lower REAL,
    trend INTEGER, bull_flip INTEGER, bear_flip INTEGER,
    entry_bull INTEGER, entry_bear INTEGER,
    length INTEGER NOT NULL DEFAULT 70,
    mult REAL NOT NULL DEFAULT 1.2,
    PRIMARY KEY (symbol, granularity, length, mult, epoch)
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    config_id TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    backend TEXT,
    path TEXT,
    metrics_json TEXT,
    split_json TEXT,
    features_json TEXT,
    n_rows INTEGER
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_run_id INTEGER,
    config_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    price REAL,
    zl_trend INTEGER,
    htf_trend INTEGER,
    direction TEXT NOT NULL,
    prob REAL,
    threshold REAL,
    signal INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending',
    outcome_json TEXT,
    resolved_at INTEGER,
    created_at INTEGER NOT NULL,
    UNIQUE (config_id, symbol, direction, epoch)
);
CREATE INDEX IF NOT EXISTS idx_predictions_lookup
    ON predictions (config_id, symbol, status, epoch);
CREATE TABLE IF NOT EXISTS backtests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    config_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    artifact_id TEXT,
    created_at INTEGER NOT NULL,
    start_epoch INTEGER,
    end_epoch INTEGER,
    params_json TEXT,
    results_json TEXT
);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    backtest_id INTEGER NOT NULL,
    strategy TEXT NOT NULL,
    side INTEGER,
    entry_epoch INTEGER,
    entry_price REAL,
    exit_epoch INTEGER,
    exit_price REAL,
    reason TEXT,
    pnl_price REAL,
    r_multiple REAL,
    bars_held INTEGER,
    early INTEGER,
    prob REAL
);
CREATE INDEX IF NOT EXISTS idx_trades_backtest ON trades (backtest_id, strategy);
CREATE TABLE IF NOT EXISTS runtime_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS history_fetch (
    symbol TEXT NOT NULL,
    source TEXT NOT NULL,
    bucket TEXT NOT NULL,
    granularity INTEGER NOT NULL,
    bars INTEGER,
    fetched_at INTEGER NOT NULL,
    PRIMARY KEY (symbol, source, bucket, granularity)
);
"""


def connect(path: str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or cfgmod.db_path(), timeout=30, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Bring databases created by older versions up to the current schema."""
    cols = [r[1] for r in conn.execute("PRAGMA table_info(indicator)").fetchall()]
    if cols and "length" not in cols:
        # indicator states are now keyed by (length, mult) so pairs with their own
        # Zero Lag settings can keep their own states.
        conn.executescript("""
            ALTER TABLE indicator RENAME TO indicator_legacy;
            CREATE TABLE indicator (
                symbol TEXT NOT NULL,
                granularity INTEGER NOT NULL,
                epoch INTEGER NOT NULL,
                zlema REAL, atr REAL, volatility REAL, upper REAL, lower REAL,
                trend INTEGER, bull_flip INTEGER, bear_flip INTEGER,
                entry_bull INTEGER, entry_bear INTEGER,
                length INTEGER NOT NULL DEFAULT 70,
                mult REAL NOT NULL DEFAULT 1.2,
                PRIMARY KEY (symbol, granularity, length, mult, epoch)
            );
            INSERT INTO indicator (symbol, granularity, epoch, zlema, atr, volatility, upper, lower,
                                   trend, bull_flip, bear_flip, entry_bull, entry_bear, length, mult)
                SELECT symbol, granularity, epoch, zlema, atr, volatility, upper, lower,
                       trend, bull_flip, bear_flip, entry_bull, entry_bear, 70, 1.2
                FROM indicator_legacy;
            DROP TABLE indicator_legacy;
        """)
    bcols = [r[1] for r in conn.execute("PRAGMA table_info(backtests)").fetchall()]
    if bcols and "artifact_id" not in bcols:
        conn.execute("ALTER TABLE backtests ADD COLUMN artifact_id TEXT")
    conn.commit()


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    _migrate(conn)
    conn.commit()


def open_db(path: str | None = None) -> sqlite3.Connection:
    conn = connect(path)
    init_db(conn)
    return conn


# --------------------------------------------------------------------------- candles

def upsert_candles(conn, symbol: str, granularity: int, rows: list[dict], source: str = "deriv",
                   overwrite: bool = True) -> int:
    """Store closed candles. rows: dicts with epoch, open, high, low, close."""
    if not rows:
        return 0
    data = [(symbol, int(granularity), int(r["epoch"]), float(r["open"]), float(r["high"]),
             float(r["low"]), float(r["close"]), source) for r in rows]
    verb = "INSERT INTO" if overwrite else "INSERT OR IGNORE INTO"
    sql = (f"{verb} candles (symbol, granularity, epoch, open, high, low, close, source) "
           "VALUES (?,?,?,?,?,?,?,?) ")
    if overwrite:
        sql += ("ON CONFLICT(symbol, granularity, epoch) DO UPDATE SET "
                "open=excluded.open, high=excluded.high, low=excluded.low, "
                "close=excluded.close, source=excluded.source")
    conn.executemany(sql, data)
    conn.commit()
    return len(data)


def load_candles(conn, symbol: str, granularity: int, limit: int | None = None,
                 end_epoch: int | None = None, start_epoch: int | None = None) -> pd.DataFrame:
    """Return candles ascending by epoch: columns epoch, open, high, low, close, source."""
    sql = "SELECT epoch, open, high, low, close, source FROM candles WHERE symbol=? AND granularity=?"
    params: list = [symbol, int(granularity)]
    if end_epoch is not None:
        sql += " AND epoch <= ?"
        params.append(int(end_epoch))
    if start_epoch is not None:
        sql += " AND epoch >= ?"
        params.append(int(start_epoch))
    sql += " ORDER BY epoch DESC"
    if limit:
        sql += " LIMIT ?"
        params.append(int(limit))
    df = pd.read_sql_query(sql, conn, params=params)
    return df.sort_values("epoch").reset_index(drop=True)


def latest_candle_epoch(conn, symbol: str, granularity: int) -> int | None:
    row = conn.execute("SELECT MAX(epoch) FROM candles WHERE symbol=? AND granularity=?",
                       (symbol, int(granularity))).fetchone()
    return int(row[0]) if row and row[0] is not None else None


def history_done(conn, symbol: str, source: str, granularity: int) -> set[str]:
    """Bucket keys already imported for one symbol and timeframe."""
    rows = conn.execute(
        "SELECT bucket FROM history_fetch WHERE symbol=? AND source=? AND granularity=?",
        (symbol, source, int(granularity))).fetchall()
    return {r[0] for r in rows}


def mark_history_fetch(conn, symbol: str, source: str, bucket: str, granularity: int,
                       bars: int) -> None:
    conn.execute(
        "INSERT INTO history_fetch (symbol, source, bucket, granularity, bars, fetched_at) "
        "VALUES (?,?,?,?,?,?) ON CONFLICT(symbol, source, bucket, granularity) DO UPDATE SET "
        "bars=excluded.bars, fetched_at=excluded.fetched_at",
        (symbol, source, bucket, int(granularity), int(bars), int(time.time())),
    )


def oldest_deriv_epoch(conn, symbol: str, granularity: int) -> int | None:
    row = conn.execute(
        "SELECT MIN(epoch) FROM candles WHERE symbol=? AND granularity=? AND source='deriv'",
        (symbol, int(granularity))).fetchone()
    return int(row[0]) if row and row[0] is not None else None


def candle_counts(conn) -> list[dict]:
    rows = conn.execute(
        "SELECT symbol, granularity, COUNT(*) n, MIN(epoch) first_epoch, MAX(epoch) last_epoch "
        "FROM candles GROUP BY symbol, granularity ORDER BY symbol, granularity"
    ).fetchall()
    return [{"symbol": r[0], "granularity": r[1], "bars": r[2], "first_epoch": r[3],
             "last_epoch": r[4]} for r in rows]


def candle_summary(conn, symbol: str, granularity: int) -> tuple[int, int | None, int | None]:
    """Cheap count and epoch range for one series, without loading rows."""
    row = conn.execute(
        "SELECT COUNT(*), MIN(epoch), MAX(epoch) FROM candles WHERE symbol=? AND granularity=?",
        (symbol, int(granularity)),
    ).fetchone()
    n = int(row[0]) if row and row[0] is not None else 0
    first = int(row[1]) if row and row[1] is not None else None
    last = int(row[2]) if row and row[2] is not None else None
    return n, first, last


# --------------------------------------------------------------------------- indicator states

def save_indicator(conn, symbol: str, granularity: int, exec_df: pd.DataFrame,
                   length: int = 70, mult: float = 1.2) -> pd.DataFrame:
    """Compute and persist the Zero Lag state for every execution bar.

    States are stored per (symbol, timeframe, length, mult), so the general
    settings and per-pair Zero Lag settings can each keep their own states.
    """
    ind = zero_lag(exec_df, length=length, mult=mult)
    epochs = exec_df["epoch"].to_numpy()
    data = []
    for i in range(len(ind)):
        r = ind.iloc[i]
        z = r["zlema"]
        data.append((
            symbol, int(granularity), int(epochs[i]),
            None if np.isnan(z) else float(z),
            None if np.isnan(r["atr"]) else float(r["atr"]),
            None if np.isnan(r["volatility"]) else float(r["volatility"]),
            None if np.isnan(r["upper"]) else float(r["upper"]),
            None if np.isnan(r["lower"]) else float(r["lower"]),
            int(r["trend"]), int(bool(r["bull_flip"])), int(bool(r["bear_flip"])),
            int(bool(r["entry_bull"])), int(bool(r["entry_bear"])),
            int(length), float(mult),
        ))
    conn.executemany(
        "INSERT INTO indicator (symbol, granularity, epoch, zlema, atr, volatility, upper, lower, "
        "trend, bull_flip, bear_flip, entry_bull, entry_bear, length, mult) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(symbol, granularity, length, mult, epoch) DO UPDATE SET "
        "zlema=excluded.zlema, atr=excluded.atr, volatility=excluded.volatility, "
        "upper=excluded.upper, lower=excluded.lower, trend=excluded.trend, "
        "bull_flip=excluded.bull_flip, bear_flip=excluded.bear_flip, "
        "entry_bull=excluded.entry_bull, entry_bear=excluded.entry_bear",
        data,
    )
    conn.commit()
    return ind


def load_indicator(conn, symbol: str, granularity: int, limit: int | None = None,
                   length: int | None = None, mult: float | None = None) -> pd.DataFrame:
    sql = ("SELECT epoch, " + ", ".join(INDICATOR_COLUMNS) +
           " FROM indicator WHERE symbol=? AND granularity=?")
    params: list = [symbol, int(granularity)]
    if length is not None:
        sql += " AND length=?"
        params.append(int(length))
    if mult is not None:
        sql += " AND mult=?"
        params.append(float(mult))
    sql += " ORDER BY epoch DESC"
    if limit:
        sql += " LIMIT ?"
        params.append(int(limit))
    df = pd.read_sql_query(sql, conn, params=params)
    return df.sort_values("epoch").reset_index(drop=True)


# --------------------------------------------------------------------------- runtime / models

def set_state(conn, key: str, value: dict) -> None:
    conn.execute(
        "INSERT INTO runtime_state(key, value, updated_at) VALUES (?,?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
        (key, json.dumps(value, default=str), int(time.time())),
    )
    conn.commit()


def get_state(conn, key: str) -> dict | None:
    row = conn.execute("SELECT value, updated_at FROM runtime_state WHERE key=?", (key,)).fetchone()
    if not row:
        return None
    try:
        val = json.loads(row[0])
    except Exception:
        val = {}
    val["_updated_at"] = row[1]
    return val


# --------------------------------------------------------------------------- alerts

def add_alert(conn, alert: dict) -> dict:
    """Append one signal alert to the feed kept in runtime_state (last 50)."""
    state = get_state(conn, "alerts") or {}
    items = list(state.get("items") or [])
    last_id = int(state.get("last_id") or 0) + 1
    saved = dict(alert)
    saved["id"] = last_id
    items = (items + [saved])[-50:]
    set_state(conn, "alerts", {"last_id": last_id, "items": items})
    return saved


def get_alerts(conn, limit: int = 30) -> list[dict]:
    """Alerts, newest first."""
    state = get_state(conn, "alerts") or {}
    items = list(state.get("items") or [])
    return items[-int(limit):][::-1]


def save_model_run(conn, config_id: str, artifact: dict, path: str, metrics: dict,
                   split: dict, features: list, n_rows: int) -> int:
    cur = conn.execute(
        "INSERT INTO model_runs (config_id, created_at, backend, path, metrics_json, split_json, "
        "features_json, n_rows) VALUES (?,?,?,?,?,?,?,?)",
        (config_id, int(time.time()), artifact.get("backend"), path, json.dumps(metrics, default=str),
         json.dumps(split, default=str), json.dumps(features), int(n_rows)),
    )
    conn.commit()
    return int(cur.lastrowid)


def latest_model_run(conn, config_id: str) -> dict | None:
    row = conn.execute(
        "SELECT id, config_id, created_at, backend, path, metrics_json, split_json, n_rows "
        "FROM model_runs WHERE config_id=? ORDER BY id DESC LIMIT 1", (config_id,)
    ).fetchone()
    if not row:
        return None
    return {"id": row[0], "config_id": row[1], "created_at": row[2], "backend": row[3],
            "path": row[4], "metrics": json.loads(row[5] or "{}"),
            "split": json.loads(row[6] or "{}"), "n_rows": row[7]}


# --------------------------------------------------------------------------- predictions

def insert_prediction(conn, model_run_id, config_id, symbol, epoch, price, zl_trend, htf_trend,
                      direction, prob, threshold, signal: bool) -> bool:
    cur = conn.execute(
        "INSERT OR IGNORE INTO predictions (model_run_id, config_id, symbol, epoch, price, zl_trend, "
        "htf_trend, direction, prob, threshold, signal, status, created_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,'pending',?)",
        (model_run_id, config_id, symbol, int(epoch), price, zl_trend, htf_trend, direction,
         prob, threshold, int(bool(signal)), int(time.time())),
    )
    conn.commit()
    return cur.rowcount > 0


def resolve_prediction(conn, pred_id: int, outcome: dict) -> None:
    conn.execute(
        "UPDATE predictions SET status='resolved', outcome_json=?, resolved_at=? WHERE id=?",
        (json.dumps(outcome, default=str), int(time.time()), int(pred_id)),
    )
    conn.commit()


def pending_predictions(conn, config_id: str | None = None, symbol: str | None = None,
                        up_to_epoch: int | None = None) -> list[dict]:
    sql = ("SELECT id, model_run_id, config_id, symbol, epoch, price, zl_trend, htf_trend, "
           "direction, prob, threshold, signal FROM predictions WHERE status='pending'")
    params: list = []
    if config_id:
        sql += " AND config_id=?"
        params.append(config_id)
    if symbol:
        sql += " AND symbol=?"
        params.append(symbol)
    if up_to_epoch is not None:
        sql += " AND epoch <= ?"
        params.append(int(up_to_epoch))
    sql += " ORDER BY epoch ASC"
    cols = ["id", "model_run_id", "config_id", "symbol", "epoch", "price", "zl_trend", "htf_trend",
            "direction", "prob", "threshold", "signal"]
    return [dict(zip(cols, r)) for r in conn.execute(sql, params).fetchall()]


def save_backtest(conn, config_id: str, symbol: str, start_epoch: int, end_epoch: int,
                  params: dict, results: dict, trades: dict[str, list[dict]],
                  artifact_id: str | None = None) -> int:
    cur = conn.execute(
        "INSERT INTO backtests (config_id, symbol, artifact_id, created_at, start_epoch, end_epoch, "
        "params_json, results_json) VALUES (?,?,?,?,?,?,?,?)",
        (config_id, symbol, artifact_id, int(time.time()), int(start_epoch), int(end_epoch),
         json.dumps(params, default=str), json.dumps(results, default=str)),
    )
    bid = int(cur.lastrowid)
    rows = []
    for strategy, tlist in trades.items():
        for t in tlist:
            rows.append((bid, strategy, t["side"], t["entry_epoch"], t["entry_price"],
                         t["exit_epoch"], t["exit_price"], t["reason"], t["pnl_price"],
                         t["r_multiple"], t["bars_held"], int(bool(t["early"])), t.get("prob")))
    conn.executemany(
        "INSERT INTO trades (backtest_id, strategy, side, entry_epoch, entry_price, exit_epoch, "
        "exit_price, reason, pnl_price, r_multiple, bars_held, early, prob) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows,
    )
    conn.commit()
    return bid


def latest_backtests(conn) -> list[dict]:
    rows = conn.execute(
        "SELECT id, config_id, symbol, created_at, start_epoch, end_epoch, results_json, artifact_id "
        "FROM backtests ORDER BY id DESC"
    ).fetchall()
    seen = set()
    out = []
    for r in rows:
        key = (r[1], r[2])
        if key in seen:
            continue
        seen.add(key)
        out.append({"id": r[0], "config_id": r[1], "symbol": r[2], "created_at": r[3],
                    "start_epoch": r[4], "end_epoch": r[5], "results": json.loads(r[6] or "{}"),
                    "artifact_id": r[7]})
    return out

"""Write a Markdown report of the latest run from the SQLite database.

Usage:  python tools/make_report.py [output.md]
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from zlengine import config as cfgmod, storage  # noqa: E402


def iso(e):
    if e is None:
        return "-"
    return datetime.fromtimestamp(int(e), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def pct(v, d=1):
    return "-" if v is None else f"{v * 100:.{d}f}%"


def num(v, d=2):
    return "-" if v is None else f"{v:.{d}f}"


def main(out_path: str) -> None:
    conn = storage.open_db()
    cfg = cfgmod.load_config(conn)
    L: list[str] = []
    L.append("# First run report")
    L.append("")
    L.append(f"Generated {iso(time.time())} from `{cfgmod.db_path()}`.")
    L.append("")

    # ---------------------------------------------------------------- data
    L.append("## Data stored")
    L.append("")
    L.append("| Symbol | TF | Bars | First | Last |")
    L.append("| --- | --- | ---: | --- | --- |")
    for c in storage.candle_counts(conn):
        L.append(f"| {c['symbol']} | {cfgmod.tf_name(c['granularity'])} | {c['bars']:,} | "
                 f"{iso(c['first_epoch'])} | {iso(c['last_epoch'])} |")
    L.append("")
    ind_n = conn.execute("SELECT COUNT(*) FROM indicator").fetchone()[0]
    L.append(f"Indicator states stored: {ind_n:,} rows (execution timeframes).")
    L.append("")

    # ---------------------------------------------------------------- models
    L.append("## Models (holdout test slice: last 15% of labeled bars)")
    L.append("")
    for cid in cfg["strategies"]:
        run = storage.latest_model_run(conn, cid)
        if not run:
            L.append(f"### {cid}: no model")
            continue
        m = run["metrics"]
        L.append(f"### {cid} — backend `{run['backend']}`, {run['n_rows']:,} labeled rows, "
                 f"{iso(run['created_at'])}")
        L.append("")
        L.append("| Target | Test rows | Base rate | AUC | Avg precision | Brier | Precision @thr | Recall @thr |")
        L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for t, label in (("up_early", "Early up (before BUY)"), ("down_early", "Early down (before SELL)"),
                         ("up_exhaust", "Up-trend exhaustion"), ("down_exhaust", "Down-trend exhaustion")):
            x = m.get(t, {})
            L.append(f"| {label} | {x.get('n_test', '-')} | {pct(x.get('base_rate'))} | {num(x.get('auc'), 3)} | "
                     f"{num(x.get('average_precision'), 3)} | {num(x.get('brier'), 3)} | "
                     f"{pct(x.get('precision'))} | {pct(x.get('recall'))} |")
        L.append("")

    # ---------------------------------------------------------------- backtests
    L.append("## Out-of-sample backtest: Zero Lag alone vs ML-assisted")
    L.append("")
    L.append("R = profit divided by the initial stop distance. Cost applied per side. "
             "Same higher-timeframe filter and trade lifecycle for both arms.")
    L.append("")
    L.append("| Config | Symbol | OOS window | Trades ZL | Total R ZL | Win ZL | Trades ML | Total R ML | Win ML | Early entries | Max DD ZL / ML |")
    L.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for b in storage.latest_backtests(conn):
        bm = b["results"].get("baseline", {}).get("metrics", {})
        mm = b["results"].get("ml", {}).get("metrics", {})
        L.append(f"| {b['config_id']} | {b['symbol']} | {iso(b['start_epoch'])[:16]} → {iso(b['end_epoch'])[:16]} | "
                 f"{bm.get('trades', 0)} | {num(bm.get('total_r'))} | {pct(bm.get('win_rate'))} | "
                 f"{mm.get('trades', 0)} | {num(mm.get('total_r'))} | {pct(mm.get('win_rate'))} | "
                 f"{mm.get('early_trades', 0)} | {num(bm.get('max_drawdown_r'))} / {num(mm.get('max_drawdown_r'))} |")
    L.append("")

    # ---------------------------------------------------------------- early predictions
    L.append("## Early-prediction quality at the configured threshold (out-of-sample)")
    L.append("")
    L.append("| Config | Symbol | Dir | Signals | Hit rate | Median lead (bars) | MFE (ATR) | MAE (ATR) | Adverse first | Better entry | Entry gain (ATR) | PnL ML vs ZL (ATR) |")
    L.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for b in storage.latest_backtests(conn):
        es = b["results"].get("early_signals", {})
        for d, name in (("up", "up"), ("down", "down")):
            e = es.get("directions", {}).get(d, {}).get("configured", {})
            L.append(f"| {b['config_id']} | {b['symbol']} | {name} | {e.get('n_signals', 0)} | {pct(e.get('hit_rate'))} | "
                     f"{num(e.get('median_lead_bars'), 1)} | {num(e.get('mean_mfe_atr'))} | {num(e.get('mean_mae_atr'))} | "
                     f"{pct(e.get('adverse_first_rate'))} | {pct(e.get('pct_better_entry'))} | "
                     f"{num(e.get('mean_entry_improvement_atr'))} | {num(e.get('mean_pnl_ml_atr'))} vs {num(e.get('mean_pnl_zl_atr'))} |")
    L.append("")
    L.append("Hit rate: Zero Lag confirmed the flip within the horizon. Median lead: bars between the signal and "
             "the confirmation. MAE is measured from the signal close; it can be negative when price never traded "
             "against the entry. Adverse first: 1 ATR against before 1 ATR for. Better entry: how often the early "
             "entry price beat the Zero Lag confirmation price. PnL: both entries marked to the same exit.")
    L.append("")

    # ---------------------------------------------------------------- forward
    L.append("## Forward observer")
    L.append("")
    fwd = storage.get_state(conn, "forward") or {}
    L.append(f"- Running when this report was made: **{'yes' if fwd.get('running') else 'no'}**; "
             f"started {iso(fwd.get('started_at'))}; last update {iso(fwd.get('_updated_at'))}")
    L.append(f"- Evaluations: {fwd.get('evaluations', 0)}; resolved predictions: {fwd.get('resolutions', 0)}; "
             f"reconnects: {fwd.get('reconnects', 0)}")
    L.append("- The observer sends no orders.")
    L.append("")
    rows = conn.execute(
        "SELECT config_id, symbol, direction, epoch, prob, threshold, signal, status, outcome_json "
        "FROM predictions ORDER BY status='resolved' DESC, epoch DESC LIMIT 400").fetchall()
    if rows:
        L.append("| Config | Symbol | Bar | Dir | Prob | Signal | Outcome |")
        L.append("| --- | --- | --- | --- | ---: | --- | --- |")
        shown = 0
        for r in rows:
            oc = json.loads(r[8]) if r[8] else None
            if oc is None:
                out = "pending"
            elif oc.get("confirmed"):
                out = (f"hit: confirmed after {oc.get('lead_bars')} bars, MFE {oc.get('mfe_atr')} ATR, "
                       f"MAE {oc.get('mae_atr')} ATR, entry gain {oc.get('improvement_atr')} ATR, "
                       f"PnL {oc.get('pnl_ml_atr')} vs {oc.get('pnl_zl_atr')} ATR")
            else:
                out = f"no flip within horizon (MFE {oc.get('mfe_atr')} ATR, MAE {oc.get('mae_atr')} ATR)"
            L.append(f"| {r[0]} | {r[1]} | {iso(r[3])[:16]} | {r[2]} | {num(r[4], 3)} | "
                     f"{'SIGNAL' if r[6] else '-'} | {out} |")
            shown += 1
            if shown >= 40:
                break
        L.append("")
    counts = dict(conn.execute("SELECT status, COUNT(*) FROM predictions GROUP BY status").fetchall())
    sig = conn.execute(
        "SELECT COUNT(*), SUM(CASE WHEN status='resolved' THEN 1 ELSE 0 END) FROM predictions WHERE signal=1"
    ).fetchone()
    L.append(f"Prediction rows: {counts.get('pending', 0)} pending, {counts.get('resolved', 0)} resolved. "
             f"Early-signal rows: {sig[0] or 0} ({sig[1] or 0} resolved).")
    L.append("")
    L.append("Full forward-testing takes weeks of completed observations. This is the first observer run, not a verdict.")
    L.append("")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"wrote {out_path} ({len(L)} lines)")
    conn.close()


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "reports", "first_run.md")
    main(target)

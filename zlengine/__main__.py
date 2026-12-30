"""Command line interface: python -m zlengine <command>."""
from __future__ import annotations

import argparse
import json
import sys
import time

from . import __version__, config as cfgmod, pipeline, storage


def _cids(s: str | None) -> list[str] | None:
    if not s:
        return None
    return [c.strip() for c in s.split(",") if c.strip()]


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:  # noqa: BLE001
        pass
    p = argparse.ArgumentParser(prog="zlengine", description="Zero Lag ML engine")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("collect", "train", "backtest", "run-all"):
        sp = sub.add_parser(name)
        sp.add_argument("--configs", default=None, help="comma list, e.g. scalp,intermediate")
        sp.add_argument("--symbols", default=None, help="comma list, e.g. XAUUSD,USDCAD")
    f = sub.add_parser("forward", help="live observer (records predictions, sends no orders)")
    f.add_argument("--duration", type=int, default=0, help="seconds; 0 = until stopped")
    f.add_argument("--configs", default=None)
    ih = sub.add_parser("import-history", help="download older candles from Dukascopy for the per-pair history years")
    ih.add_argument("--configs", default=None, help="comma list, e.g. scalp,intermediate")
    ih.add_argument("--symbols", default=None, help="comma list, e.g. XAUUSD,USDCAD")
    sub.add_parser("resolve", help="resolve pending predictions from stored candles")
    sv = sub.add_parser("serve", help="web app for monitoring, configuration and evaluation")
    sv.add_argument("--host", default="0.0.0.0")
    sv.add_argument("--port", type=int, default=8000)
    v = sub.add_parser("verify", help="compare with a TradingView export CSV")
    v.add_argument("--csv", required=True)
    v.add_argument("--length", type=int, default=70)
    v.add_argument("--mult", type=float, default=1.2)
    sub.add_parser("status", help="print stored data, models and predictions summary")

    args = p.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn
        uvicorn.run("zlengine.api:app", host=args.host, port=args.port, log_level="info")
        return 0
    if args.cmd == "verify":
        from .verify import verify_csv
        res = verify_csv(args.csv, length=args.length, mult=args.mult)
        return 0 if res["match"] else 1

    conn = storage.open_db()
    cfg = cfgmod.load_config(conn)
    try:
        def _syms(s):
            return [x.strip() for x in s.split(",") if x.strip()] if s else None
        if args.cmd == "collect":
            pipeline.collect(conn, cfg, only=_cids(args.configs), symbols=_syms(args.symbols))
        elif args.cmd == "train":
            pipeline.train_all(conn, cfg, only=_cids(args.configs), symbols=_syms(args.symbols))
        elif args.cmd == "backtest":
            pipeline.backtest_all(conn, cfg, only=_cids(args.configs), symbols=_syms(args.symbols))
        elif args.cmd == "run-all":
            pipeline.run_all(conn, cfg, only=_cids(args.configs), symbols=_syms(args.symbols))
        elif args.cmd == "import-history":
            from . import history as histmod
            histmod.import_history(conn, cfg, only=_cids(args.configs), symbols=_syms(args.symbols))
        elif args.cmd == "forward":
            from .forward import run_forward
            run_forward(cfg, duration=args.duration or None, config_ids=_cids(args.configs))
        elif args.cmd == "resolve":
            from .forward import resolve_pending
            total = 0
            for cid, strat in cfg["strategies"].items():
                for sym in strat["symbols"]:
                    n = resolve_pending(conn, cfg, cid, sym)
                    total += n
                    if n:
                        print(f"[resolve] {cid}/{sym}: {n}")
            print(f"[resolve] total resolved: {total}")
        elif args.cmd == "status":
            _print({
                "db": cfgmod.db_path(),
                "candles": storage.candle_counts(conn),
                "models": {aid: storage.latest_model_run(conn, aid)
                           for cid in cfg["strategies"]
                           for aid in cfgmod.model_groups(cfg, cid)},
                "forward": storage.get_state(conn, "forward"),
                "predictions": dict(conn.execute(
                    "SELECT status, COUNT(*) FROM predictions GROUP BY status").fetchall()),
                "signals": conn.execute(
                    "SELECT COUNT(*) FROM predictions WHERE signal=1").fetchone()[0],
                "backtests": [{k: v for k, v in b.items() if k != "results"}
                              for b in storage.latest_backtests(conn)],
            })
    except KeyboardInterrupt:
        print("interrupted")
        return 130
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

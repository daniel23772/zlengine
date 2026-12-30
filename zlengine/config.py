"""Configuration defaults and helpers. User edits are saved in SQLite."""
from __future__ import annotations

import copy
import json
import os

DATA_DIR = os.environ.get("ZLENGINE_DATA_DIR", os.path.join(os.getcwd(), "data"))

DERIV_PUBLIC_WS = "wss://api.derivws.com/trading/v1/options/ws/public"
DERIV_LEGACY_WS = "wss://ws.derivws.com/websockets/v3?app_id=1089"
BIQUOTE_URL = "https://biquote.io/api/{symbol}/ohlc"

DEFAULT_CONFIG: dict = {
    "symbols": {
        "XAUUSD": {"deriv": "frxXAUUSD", "biquote": "XAUUSD", "label": "Gold", "cost": 0.30},
        "BTCUSD": {"deriv": "cryBTCUSD", "biquote": "BTCUSD", "label": "Bitcoin", "cost": 40.0},
        "EURUSD": {"deriv": "frxEURUSD", "biquote": "EURUSD", "label": "Euro", "cost": 0.00012},
        "USDCAD": {"deriv": "frxUSDCAD", "biquote": "USDCAD", "label": "US/Canada", "cost": 0.00015},
    },
    # Starting configurations, not fixed requirements.
    # exec_tf / htf_tf / horizon are in seconds / bars of the execution timeframe.
    "strategies": {
        "scalp": {
            "label": "Scalp",
            "symbols": ["XAUUSD", "BTCUSD", "EURUSD", "USDCAD"],
            "exec_tf": 60,
            "htf_tf": 900,
            "length": 70,
            "mult": 1.2,
            "horizon": 15,
            "history_years": 1,
            "entry_threshold": 0.60,
            "exhaust_threshold": 0.65,
            "overrides": {},
        },
        "intermediate": {
            "label": "Intermediate",
            "symbols": ["XAUUSD", "BTCUSD", "EURUSD", "USDCAD"],
            "exec_tf": 900,
            "htf_tf": 3600,
            "length": 70,
            "mult": 1.2,
            "horizon": 12,
            "history_years": 3,
            "entry_threshold": 0.60,
            "exhaust_threshold": 0.65,
            "overrides": {},
        },
        "long": {
            "label": "Long-term",
            "symbols": ["XAUUSD", "BTCUSD", "EURUSD", "USDCAD"],
            "exec_tf": 14400,
            "htf_tf": 86400,
            "length": 70,
            "mult": 1.2,
            "horizon": 8,
            "history_years": 5,
            "entry_threshold": 0.60,
            "exhaust_threshold": 0.65,
            "overrides": {},
        },
    },
    "collection": {
        # Max pages of <=2000 closed candles per (symbol, timeframe) for Deriv.
        "max_pages": {"60": 4, "300": 6, "900": 12, "1800": 8, "3600": 4, "14400": 3, "86400": 3},
        "biquote_fallback": True,
    },
    "model": {
        "train_frac": 0.70,
        "val_frac": 0.15,
        "n_estimators": 400,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample": 0.8,
        "reg_lambda": 1.0,
        "random_state": 42,
    },
    "forward": {
        # Record a signal row only when a model probability passes the thresholds.
        "record_all_bars": True,
    },
    "history": {
        # Bulk history import from Dukascopy (see history.py): parallel requests,
        # timeout and retries per request. The import is resumable.
        "workers": 3,
        "timeout": 25,
        "retries": 4,
    },
    "alerts": {
        # Optional POST URL for phone push (for example https://ntfy.sh/your-topic).
        "push_url": "",
        # Repeat the in-page banner and sound until Dismiss. 0 turns the repeat off.
        "repeat_minutes": 5,
    },
}

TF_NAMES = {
    60: "1m", 120: "2m", 180: "3m", 300: "5m", 600: "10m", 900: "15m", 1800: "30m",
    3600: "1H", 7200: "2H", 14400: "4H", 28800: "8H", 86400: "1D",
}


def data_dir() -> str:
    os.makedirs(DATA_DIR, exist_ok=True)
    return DATA_DIR


def db_path() -> str:
    return os.path.join(data_dir(), "zlengine.db")


def model_dir() -> str:
    p = os.path.join(data_dir(), "models")
    os.makedirs(p, exist_ok=True)
    return p


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(conn=None) -> dict:
    """Defaults merged with the settings saved from the app/CLI."""
    saved = {}
    if conn is not None:
        row = conn.execute("SELECT value FROM settings WHERE key='config'").fetchone()
        if row:
            try:
                saved = json.loads(row[0])
            except Exception:
                saved = {}
    return _merge(DEFAULT_CONFIG, saved)


def save_config(conn, cfg: dict) -> None:
    conn.execute(
        "INSERT INTO settings(key, value) VALUES('config', ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (json.dumps(cfg),),
    )
    conn.commit()


def tf_name(tf: int) -> str:
    return TF_NAMES.get(int(tf), f"{int(tf)}s")


# --------------------------------------------------------------------------- per-pair settings
# A pair is one strategy configuration plus one symbol (for example scalp / XAUUSD).
# General settings live on the strategy; a pair may override any of these fields.
# Structural fields change the features or labels, so a pair that overrides one of
# them trains and uses its own model artifact. Thresholds only change when a signal
# fires, so a threshold-only override keeps sharing the general model.
OVERRIDABLE_FIELDS = ("exec_tf", "htf_tf", "length", "mult", "horizon",
                      "entry_threshold", "exhaust_threshold", "history_years")
# Structural fields change the features or labels, so a pair that overrides one of
# them needs its own model. history_years only limits the training rows of that
# pair, so pairs can keep sharing a model while each uses its own history window.
STRUCTURAL_FIELDS = ("exec_tf", "htf_tf", "length", "mult", "horizon")
SECONDS_PER_YEAR = 365.25 * 86400
PAIR_TF_CHOICES = (60, 300, 900, 1800, 3600, 14400, 86400)


def pair_override(strategy: dict, symbol: str) -> dict:
    """Valid override fields for one pair (empty dict when the pair follows general)."""
    ov = (strategy.get("overrides") or {}).get(symbol) or {}
    return {k: v for k, v in ov.items() if k in OVERRIDABLE_FIELDS and v is not None}


def effective_strategy(cfg: dict, config_id: str, symbol: str) -> dict:
    """Settings a pair uses: general strategy settings plus its own overrides.

    An override always wins over the general value. Removing the override (reset to
    general) makes the pair follow the general settings again.
    """
    strat = cfg["strategies"][config_id]
    out = {k: strat[k] for k in OVERRIDABLE_FIELDS if k in strat}
    out.update(pair_override(strat, symbol))
    out["config_id"] = config_id
    out["symbol"] = symbol
    return out


def _signature(settings: dict) -> tuple:
    return tuple(int(settings[k]) if k in ("exec_tf", "htf_tf", "length", "horizon")
                 else round(float(settings[k]), 10) for k in STRUCTURAL_FIELDS)


def artifact_id(cfg: dict, config_id: str, symbol: str) -> str:
    """Model artifact id for one pair.

    Pairs whose structural settings equal the general ones share the general model
    (`config_id`). A pair with a structural override gets its own model
    (`config_id__SYMBOL`).
    """
    strat = cfg["strategies"][config_id]
    if _signature(effective_strategy(cfg, config_id, symbol)) == _signature(strat):
        return config_id
    return f"{config_id}__{symbol}"


def model_groups(cfg: dict, config_id: str) -> dict[str, list[str]]:
    """artifact id -> symbols trained together with that artifact."""
    groups: dict[str, list[str]] = {}
    for symbol in cfg["strategies"][config_id].get("symbols", []):
        if symbol in cfg["symbols"]:
            groups.setdefault(artifact_id(cfg, config_id, symbol), []).append(symbol)
    return groups


def pair_is_custom(cfg: dict, config_id: str, symbol: str) -> bool:
    return bool(pair_override(cfg["strategies"][config_id], symbol))

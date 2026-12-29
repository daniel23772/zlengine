"""Signal alerts: stored feed for the app, plus an optional push URL (for example ntfy)."""
from __future__ import annotations

import threading
import time
import urllib.parse
import urllib.request

from . import storage

KIND_LABELS = {
    "early_up": "EARLY UP",
    "early_down": "EARLY DOWN",
    "exhaust_long": "EXHAUST LONG",
    "exhaust_short": "EXHAUST SHORT",
    "test": "TEST",
}


def build_alert(kind: str, config_id: str, symbol: str, epoch, price, prob=None,
                threshold=None) -> dict:
    return {
        "kind": kind, "config_id": config_id, "symbol": symbol,
        "epoch": None if epoch is None else int(epoch),
        "price": None if price is None else float(price),
        "prob": None if prob is None else round(float(prob), 4),
        "threshold": None if threshold is None else round(float(threshold), 4),
        "time": int(time.time()),
    }


def label(alert: dict) -> str:
    return KIND_LABELS.get(alert.get("kind"), str(alert.get("kind", "")).upper())


def text(alert: dict) -> str:
    parts = [label(alert), f"{alert.get('config_id', '')}/{alert.get('symbol', '')}"]
    if alert.get("prob") is not None:
        parts.append(f"p={alert['prob']:.3f}")
    if alert.get("threshold") is not None:
        parts.append(f"threshold={alert['threshold']:.2f}")
    if alert.get("price") is not None:
        parts.append(f"price={alert['price']}")
    return " ".join(parts)


def push_alert(url: str, alert: dict, timeout: float = 8.0) -> None:
    """POST one alert as plain text. ntfy headers are included; other receivers ignore them."""
    url = (url or "").strip()
    if not url:
        return
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("push URL must start with http:// or https://")
    kind = label(alert)
    req = urllib.request.Request(
        url, data=text(alert).encode("utf-8"), method="POST",
        headers={
            "Content-Type": "text/plain; charset=utf-8",
            "Title": f"Zero Lag ML: {kind}",
            "Priority": "default" if alert.get("kind") == "test" else "high",
            "Tags": "chart_with_upwards_trend",
            "User-Agent": "zlengine/0.1",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        resp.read(1)


def record_alert(conn, alert: dict, push_url: str | None = None) -> dict:
    """Save an alert for the app feed. Send the push in the background if a URL is set."""
    saved = storage.add_alert(conn, alert)
    url = (push_url or "").strip()
    if url:
        def _send():
            try:
                push_alert(url, saved)
            except Exception:  # noqa: BLE001 - a failed push must never stop the observer
                pass
        threading.Thread(target=_send, daemon=True).start()
    return saved

"""Market data clients: Deriv WebSocket (primary) and Biquote REST (fallback)."""
from __future__ import annotations

import asyncio
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import websockets

from . import config as cfgmod


class DerivError(RuntimeError):
    pass


class DerivClient:
    """Minimal async Deriv market-data client.

    Tries the new public endpoint first and falls back to the legacy endpoint.
    Only public market-data calls are used; no account token is needed.
    """

    def __init__(self, endpoints: list[str] | None = None, timeout: float = 25.0):
        self.endpoints = list(endpoints or [cfgmod.DERIV_PUBLIC_WS, cfgmod.DERIV_LEGACY_WS])
        self.timeout = timeout
        self.ws = None
        self.url: str | None = None
        self._rid = 0

    async def connect(self) -> None:
        last = None
        for url in [self.url] + [u for u in self.endpoints if u != self.url] if self.url else self.endpoints:
            if not url:
                continue
            try:
                # ping_interval=None: Deriv does not answer keepalive pings; the
                # forward runner reconnects on its own when the stream drops.
                self.ws = await websockets.connect(url, open_timeout=self.timeout,
                                                   max_size=32_000_000, ping_interval=None)
                self.url = url
                return
            except Exception as exc:  # noqa: BLE001 - try the next endpoint
                last = exc
        self.ws = None
        raise DerivError(f"cannot connect to Deriv: {last!r}")

    async def close(self) -> None:
        if self.ws is not None:
            try:
                await self.ws.close()
            except Exception:  # noqa: BLE001
                pass
        self.ws = None

    async def call(self, payload: dict, timeout: float | None = None) -> dict:
        if self.ws is None:
            await self.connect()
        self._rid += 1
        req = dict(payload)
        req["req_id"] = self._rid
        await self.ws.send(json.dumps(req))
        deadline = time.monotonic() + (timeout or self.timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DerivError(f"timeout waiting for {payload}")
            raw = await asyncio.wait_for(self.ws.recv(), remaining)
            msg = json.loads(raw)
            if msg.get("req_id") == self._rid:
                break
        if msg.get("error"):
            err = msg["error"]
            raise DerivError(f"{err.get('code')}: {err.get('message')}")
        return msg

    async def fetch_candles(self, symbol: str, granularity: int, max_pages: int = 4,
                            now: int | None = None,
                            stop_at_epoch: int | None = None) -> tuple[list[dict], int]:
        """Fetch closed candles, newest page first, paging backwards.

        Requests are paced and retried with backoff when Deriv reports a
        rate limit. Paging stops when the returned page already reaches
        `stop_at_epoch` (history that is already stored). Returns
        (candles ascending by epoch, pages fetched). The still-forming candle
        is dropped.
        """
        now = int(time.time()) if now is None else int(now)
        granularity = int(granularity)
        end = now
        found: dict[int, dict] = {}
        pages = 0
        retries = 0
        rl_retries = 0
        for _ in range(int(max_pages) + 16):
            if pages >= int(max_pages):
                break
            try:
                msg = await self.call({
                    "ticks_history": symbol, "end": str(end), "count": 5000,
                    "style": "candles", "granularity": granularity,
                })
            except DerivError as exc:
                if "RateLimit" in str(exc) and rl_retries < 10:
                    rl_retries += 1
                    await asyncio.sleep(min(60.0, 4.0 * rl_retries))
                    continue
                raise
            except (websockets.ConnectionClosed, OSError, asyncio.TimeoutError):
                retries += 1
                if retries > 3:
                    raise
                await self.close()
                await self.connect()
                continue
            candles = msg.get("candles") or []
            if not candles:
                break
            pages += 1
            for c in candles:
                e = int(c["epoch"])
                if e + granularity <= now:
                    found[e] = {"epoch": e, "open": float(c["open"]), "high": float(c["high"]),
                                "low": float(c["low"]), "close": float(c["close"])}
            oldest = int(candles[0]["epoch"])
            if stop_at_epoch is not None and oldest <= int(stop_at_epoch):
                break
            new_end = oldest - granularity
            if new_end >= end or oldest <= 0:
                break
            end = new_end
            await asyncio.sleep(0.3)
        return [found[k] for k in sorted(found)], pages


# --------------------------------------------------------------------------- Biquote fallback

BIQUOTE_INTERVAL = {60: "1m", 300: "5m", 900: "15m", 1800: "30m", 3600: "1h", 14400: "4h", 86400: "1d"}


def fetch_biquote_candles(symbol: str, granularity: int, now: int | None = None,
                          timeout: float = 15.0) -> list[dict]:
    """Fetch the most recent closed candles from Biquote (rolling window).

    Biquote windows are short (about 300 bars on 1m, 168-192 on 15m-1h, 180 on
    4h, 500 on 1d), so this only fills gaps near the present. Failures return [].
    """
    interval = BIQUOTE_INTERVAL.get(int(granularity))
    if not interval:
        return []
    query = urllib.parse.urlencode({"interval": interval, "limit": 1000})
    url = cfgmod.BIQUOTE_URL.format(symbol=symbol) + "?" + query
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "zlengine/0.1",
                                                   "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 - fallback must never break collection
        return []
    now = int(time.time()) if now is None else int(now)
    out = []
    for b in data.get("bars", []):
        if b.get("isOpen"):
            continue
        try:
            epoch = int(datetime.strptime(b["openTime"], "%Y-%m-%dT%H:%M:%SZ")
                        .replace(tzinfo=timezone.utc).timestamp())
            row = {"epoch": epoch, "open": float(b["open"]), "high": float(b["high"]),
                   "low": float(b["low"]), "close": float(b["close"])}
        except Exception:  # noqa: BLE001
            continue
        if epoch + int(granularity) > now:
            continue
        out.append(row)
    out.sort(key=lambda r: r["epoch"])
    return out

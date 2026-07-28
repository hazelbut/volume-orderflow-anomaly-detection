"""
Thin async client for Binance's PUBLIC, unauthenticated market-data
endpoints only.

Every function in this module hits an endpoint that requires no API key,
no signature, and no account context -- exchange metadata, klines,
24h tickers, and public aggregated trades. There is intentionally no
support for authenticated endpoints (account info, order placement,
user-data streams) anywhere in this file or this package: this toolkit
is detection/research-only.

Requires `aiohttp` and `websockets` at runtime (see requirements.txt).
Network calls are isolated here so the rest of the package (indicator
math, filters, detectors, backtester) stays pure and unit-testable
without mocking a network stack.
"""
from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence

try:
    import aiohttp
except ImportError:  # pragma: no cover - optional at import time for tests
    aiohttp = None  # type: ignore

try:
    import websockets
except ImportError:  # pragma: no cover
    websockets = None  # type: ignore


FUTURES_REST_BASE = "https://fapi.binance.com"
FUTURES_WS_BASE = "wss://fstream.binance.com/ws"
SPOT_REST_BASE = "https://api.binance.com"
SPOT_WS_BASE = "wss://stream.binance.com:9443/ws"


class BinancePublicClient:
    """
    Async wrapper around Binance's public REST endpoints.

    Usage:
        async with BinancePublicClient() as client:
            symbols = await client.futures_usdt_symbols()
            klines = await client.klines("BTCUSDT", "1m", limit=100)
    """

    def __init__(self, rest_base: str = FUTURES_REST_BASE, timeout_s: float = 15.0):
        if aiohttp is None:
            raise RuntimeError(
                "aiohttp is required for BinancePublicClient; install it via "
                "requirements.txt (`pip install -r requirements.txt`)."
            )
        self.rest_base = rest_base.rstrip("/")
        self.timeout_s = timeout_s
        self._session: Optional["aiohttp.ClientSession"] = None

    async def __aenter__(self) -> "BinancePublicClient":
        self._session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        if self._session is None:
            raise RuntimeError("BinancePublicClient must be used as an async context manager")
        url = f"{self.rest_base}{path}"
        async with self._session.get(url, params=params, timeout=self.timeout_s) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def exchange_info(self) -> Dict[str, Any]:
        """`GET /fapi/v1/exchangeInfo` -- public instrument metadata."""
        return await self._get("/fapi/v1/exchangeInfo")

    async def futures_usdt_symbols(
        self, exclude_patterns: Optional[Sequence[str]] = None
    ) -> List[str]:
        """
        Return all actively trading USDT-margined perpetual symbols,
        optionally excluding any symbol containing one of
        `exclude_patterns` (e.g. leveraged tokens).
        """
        exclude_patterns = exclude_patterns or []
        data = await self.exchange_info()
        symbols: List[str] = []
        for info in data.get("symbols", []):
            if (
                info.get("quoteAsset") == "USDT"
                and info.get("contractType") == "PERPETUAL"
                and info.get("status") == "TRADING"
            ):
                symbol = info["symbol"]
                if any(p in symbol for p in exclude_patterns):
                    continue
                symbols.append(symbol)
        return symbols

    async def klines(
        self, symbol: str, interval: str = "1m", limit: int = 500
    ) -> List[List[Any]]:
        """`GET /fapi/v1/klines` -- public OHLCV history."""
        params = {"symbol": symbol.upper(), "interval": interval, "limit": min(limit, 1500)}
        return await self._get("/fapi/v1/klines", params=params)

    async def ticker_24h(self) -> List[Dict[str, Any]]:
        """`GET /fapi/v1/ticker/24hr` -- public rolling 24h stats, all symbols."""
        return await self._get("/fapi/v1/ticker/24hr")

    async def agg_trades(
        self, symbol: str, start_time_ms: int, end_time_ms: int, limit: int = 1000
    ) -> List[Dict[str, Any]]:
        """`GET /fapi/v1/aggTrades` -- public aggregated trade prints."""
        params = {
            "symbol": symbol,
            "startTime": start_time_ms,
            "endTime": end_time_ms,
            "limit": limit,
        }
        return await self._get("/fapi/v1/aggTrades", params=params)


def kline_stream_url(symbols: Sequence[str], interval: str = "1m", ws_base: str = FUTURES_WS_BASE) -> str:
    """
    Build a combined public kline WebSocket stream URL for one or more
    symbols, e.g. wss://fstream.binance.com/ws/btcusdt@kline_1m/ethusdt@kline_1m

    This is a public market-data stream -- no listen key, no API key,
    no authentication of any kind.
    """
    streams = [f"{symbol.lower()}@kline_{interval}" for symbol in symbols]
    return f"{ws_base}/{'/'.join(streams)}"


async def iter_public_kline_stream(
    symbols: Sequence[str], interval: str = "1m", ws_base: str = FUTURES_WS_BASE
) -> AsyncIterator[Dict[str, Any]]:
    """
    Connect to the public combined kline stream for `symbols` and yield
    parsed JSON messages as they arrive. Caller is responsible for
    reconnect/retry policy around this generator (see `scanner_app.py`
    for an example reconnect loop) -- this function itself does not loop
    or retry, to keep it simple and directly testable in isolation.
    """
    if websockets is None:
        raise RuntimeError(
            "websockets is required for streaming; install it via requirements.txt."
        )
    url = kline_stream_url(symbols, interval, ws_base)
    async with websockets.connect(url, ping_interval=20, ping_timeout=20) as ws:
        async for raw_message in ws:
            yield json.loads(raw_message)

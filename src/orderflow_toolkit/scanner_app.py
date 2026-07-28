"""
Illustrative live scanner orchestrator.

Wires together `binance_public` (network I/O), `candles.CandleBuffer`
(rolling per-symbol state), `volume_spike.evaluate_spike` (detection
math), and `filters` (false-positive suppression) into a runnable,
multi-symbol, WebSocket-driven scanner.

This module talks to the network and is therefore *not* covered by the
pytest suite (the test suite exercises the pure modules it wraps against
synthetic data instead). Treat this as a reference/starting point for
your own live deployment, not a finished product -- error handling,
reconnect backoff, and rate limiting here are deliberately simple.

Detection-only: this file contains no order-placement logic and never
imports account/authenticated endpoints.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional

from .binance_public import BinancePublicClient, iter_public_kline_stream
from .candles import Candle, CandleBuffer
from .config import TIMEFRAME_PRESETS, VolumeSpikeConfig
from .filters import is_real_spike, passes_liquidity_floor
from .volume_spike import VolumeAlert, evaluate_spike

logger = logging.getLogger(__name__)


class VolumeSpikeScanner:
    """
    Multi-symbol volume-spike scanner driven by the public kline
    WebSocket stream. Chunks the symbol universe across multiple
    WebSocket connections (Binance limits streams per connection) and
    funnels resulting alerts onto an asyncio.Queue for a consumer to
    print/log/persist.
    """

    def __init__(
        self,
        symbols: List[str],
        interval: str = "1m",
        config: Optional[VolumeSpikeConfig] = None,
        chunk_size: int = 150,
    ):
        self.symbols = symbols
        self.interval = interval
        self.config = config or TIMEFRAME_PRESETS.get(interval, VolumeSpikeConfig())
        self.chunk_size = chunk_size
        self.buffers: Dict[str, CandleBuffer] = {
            s: CandleBuffer(s, maxlen=max(100, self.config.volume_lookback + 5)) for s in symbols
        }
        self.alerts: "asyncio.Queue[VolumeAlert]" = asyncio.Queue()
        self._last_alert_time: Dict[str, float] = {}
        self._running = False

    async def load_history(self, client: BinancePublicClient, limit: int = 200) -> None:
        """Backfill each symbol's buffer with recent closed candles before streaming."""
        for symbol in self.symbols:
            rows = await client.klines(symbol, self.interval, limit=limit)
            for row in rows:
                self.buffers[symbol].update(Candle.from_binance_rest_kline(symbol, row))

    def _chunks(self) -> List[List[str]]:
        return [
            self.symbols[i : i + self.chunk_size]
            for i in range(0, len(self.symbols), self.chunk_size)
        ]

    async def _handle_message(self, message: dict) -> None:
        if "data" in message:
            message = message["data"]
        if "k" not in message or "s" not in message:
            return

        symbol = message["s"]
        candle = Candle.from_binance_ws_kline(symbol, message["k"])
        buffer = self.buffers.setdefault(symbol, CandleBuffer(symbol))
        buffer.update(candle)

        if not candle.is_closed:
            return
        if not buffer.is_ready(min_candles=max(10, self.config.volume_lookback // 5)):
            return

        now = datetime.now(timezone.utc).timestamp()
        cooldown_ok = (
            now - self._last_alert_time.get(symbol, 0.0) >= self.config.alert_cooldown_seconds
        )
        if not cooldown_ok:
            return

        ok, _reason = passes_liquidity_floor(
            symbol, candle.close, candle.notional_volume,
            min_volume_usd=self.config.min_volume_usd,
            blacklist_patterns=self.config.blacklist_patterns,
        )
        if not ok:
            return

        alert = evaluate_spike(symbol, buffer.volumes, buffer.closes, self.config)
        if alert is None:
            return

        is_real, reason = is_real_spike(
            buffer.volumes, buffer.closes,
            zscore_threshold=self.config.zscore_threshold,
            min_price_move_pct=self.config.min_price_move_pct,
        )
        if not is_real:
            logger.debug("Filtered %s: %s", symbol, reason)
            return

        self._last_alert_time[symbol] = now
        await self.alerts.put(alert)

    async def _run_connection(self, symbols: List[str]) -> None:
        backoff = 5
        while self._running:
            try:
                async for message in iter_public_kline_stream(symbols, self.interval):
                    if not self._running:
                        break
                    await self._handle_message(message)
                backoff = 5
            except Exception:
                logger.exception("WebSocket connection error, reconnecting in %ss", backoff)
                await asyncio.sleep(backoff)
                backoff = min(60, backoff * 2)

    async def run(self) -> None:
        self._running = True
        async with BinancePublicClient() as client:
            await self.load_history(client)

        tasks = [asyncio.create_task(self._run_connection(chunk)) for chunk in self._chunks()]
        try:
            await asyncio.gather(*tasks)
        finally:
            self._running = False

    def stop(self) -> None:
        self._running = False


async def _print_alerts_forever(scanner: VolumeSpikeScanner) -> None:
    while True:
        alert = await scanner.alerts.get()
        print(
            f"[{alert.timestamp:%H:%M:%S}] {alert.symbol}: "
            f"{alert.spike_ratio:.1f}x avg volume, z={alert.zscore:.1f}, "
            f"price {alert.price_change_pct:+.2f}%, quality={alert.quality.value}, "
            f"confidence={alert.confidence:.0%}"
        )


async def _main_async(interval: str, max_symbols: Optional[int]) -> None:
    async with BinancePublicClient() as client:
        symbols = await client.futures_usdt_symbols(
            exclude_patterns=["UP", "DOWN", "BULL", "BEAR"]
        )
    if max_symbols:
        symbols = symbols[:max_symbols]

    scanner = VolumeSpikeScanner(symbols, interval=interval)
    consumer = asyncio.create_task(_print_alerts_forever(scanner))
    try:
        await scanner.run()
    finally:
        consumer.cancel()


def main() -> None:
    """CLI entrypoint: `python -m orderflow_toolkit.scanner_app --interval 1m`."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Public-data volume-spike scanner (research/demo)")
    parser.add_argument("--interval", default="1m", choices=list(TIMEFRAME_PRESETS.keys()))
    parser.add_argument("--max-symbols", type=int, default=None, help="Limit universe size for testing")
    args = parser.parse_args()

    try:
        asyncio.run(_main_async(args.interval, args.max_symbols))
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

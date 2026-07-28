"""
Candle data structures shared by the volume-spike detector and the BB
squeeze detector.

`Candle` is a small, exchange-agnostic OHLCV record. The two classmethods
know how to parse it out of Binance's public REST kline array format and
public WebSocket kline-stream payload format -- both are unauthenticated,
publicly documented shapes with no account-specific data in them.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional


@dataclass
class Candle:
    """One OHLCV candle for a single symbol/timeframe."""

    symbol: str
    open_time_ms: int
    close_time_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    is_closed: bool = True
    quote_volume: float = 0.0
    trade_count: int = 0

    @property
    def notional_volume(self) -> float:
        """Approximate USD/quote-currency volume of this candle."""
        return self.quote_volume if self.quote_volume > 0 else self.volume * self.close

    @classmethod
    def from_binance_ws_kline(cls, symbol: str, k: Dict[str, Any]) -> "Candle":
        """Parse a candle from Binance's public `<symbol>@kline_<tf>` stream payload."""
        return cls(
            symbol=symbol,
            open_time_ms=int(k["t"]),
            close_time_ms=int(k["T"]),
            open=float(k["o"]),
            high=float(k["h"]),
            low=float(k["l"]),
            close=float(k["c"]),
            volume=float(k["v"]),
            is_closed=bool(k.get("x", False)),
            quote_volume=float(k.get("q", 0.0)),
            trade_count=int(k.get("n", 0)),
        )

    @classmethod
    def from_binance_rest_kline(cls, symbol: str, row: List[Any]) -> "Candle":
        """Parse a candle from Binance's public `GET /klines` REST response row."""
        return cls(
            symbol=symbol,
            open_time_ms=int(row[0]),
            close_time_ms=int(row[6]),
            open=float(row[1]),
            high=float(row[2]),
            low=float(row[3]),
            close=float(row[4]),
            volume=float(row[5]),
            is_closed=True,
            quote_volume=float(row[7]) if len(row) > 7 else 0.0,
            trade_count=int(row[8]) if len(row) > 8 else 0,
        )


class CandleBuffer:
    """
    Fixed-size rolling history of closed candles for one symbol, plus the
    (possibly still-open) current candle.

    This is intentionally pure/in-memory -- it has no network or file I/O,
    so it is trivially unit-testable with synthetic data.
    """

    def __init__(self, symbol: str, maxlen: int = 100):
        self.symbol = symbol
        self.maxlen = maxlen
        self.history: Deque[Candle] = deque(maxlen=maxlen)
        self.current: Optional[Candle] = None

    def update(self, candle: Candle) -> None:
        """Feed in the latest candle (open or closed) for this symbol."""
        self.current = candle
        if candle.is_closed:
            self.history.append(candle)

    @property
    def volumes(self) -> List[float]:
        return [c.notional_volume for c in self.history]

    @property
    def closes(self) -> List[float]:
        return [c.close for c in self.history]

    def average_volume(self, lookback: Optional[int] = None) -> float:
        """Mean notional volume over the trailing `lookback` closed candles."""
        vols = self.volumes
        if lookback is not None:
            vols = vols[-lookback:]
        if not vols:
            return 0.0
        return sum(vols) / len(vols)

    def is_ready(self, min_candles: int) -> bool:
        return len(self.history) >= min_candles

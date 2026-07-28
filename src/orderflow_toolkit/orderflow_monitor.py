"""
Top-N order-flow imbalance monitor.

Where `volume_spike.py` looks at aggregate candle volume, this module
looks one level deeper: given a stream of trades (with an aggressor
side), it tracks per-minute buy vs. sell notional volume per symbol and
flags symbols where *both* total traded volume and the buy-side (or
sell-side) share are monotonically increasing over several consecutive
minutes -- a simple proxy for building directional pressure, as opposed
to a single-candle volume spike that could be one large print.

All aggregation/detection logic here is pure and synchronous; the only
network code is the thin public REST client in `binance_public.py` that
supplies raw trades.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence


@dataclass
class MinuteFlow:
    """Aggregated aggressor-side buy/sell notional volume for one minute."""

    minute_ts: int
    buy_quote: float = 0.0
    sell_quote: float = 0.0

    @property
    def total_quote(self) -> float:
        return self.buy_quote + self.sell_quote

    def long_share(self) -> float:
        if self.total_quote <= 0:
            return 0.0
        return self.buy_quote / self.total_quote

    def short_share(self) -> float:
        if self.total_quote <= 0:
            return 0.0
        return self.sell_quote / self.total_quote


def aggregate_trades(minute_ts: int, trades: Sequence[dict]) -> MinuteFlow:
    """
    Aggregate a list of raw public trade records into a MinuteFlow.

    Each trade dict is expected to have the shape returned by Binance's
    public `GET /fapi/v1/aggTrades` endpoint: {'p': price, 'q': qty,
    'm': is_buyer_maker}. When the buyer is the maker, the aggressor
    (taker) was a seller, so the trade counts as sell-side flow, and
    vice versa.
    """
    flow = MinuteFlow(minute_ts=minute_ts)
    for tr in trades:
        try:
            qty = float(tr.get("q", 0.0))
            price = float(tr.get("p", 0.0))
        except (TypeError, ValueError):
            continue
        notional = qty * price
        is_buyer_maker = bool(tr.get("m", False))
        if is_buyer_maker:
            flow.sell_quote += notional
        else:
            flow.buy_quote += notional
    return flow


def detect_trend_signal(
    window: Sequence[MinuteFlow], min_consecutive: int = 2
) -> Optional[dict]:
    """
    Scan `window` (oldest-first) for the longest suffix of length >=
    min_consecutive where total notional volume is strictly increasing
    AND either the long share or the short share is also strictly
    increasing across the same span. Returns a dict describing the
    longest such run, or None.
    """
    n = len(window)
    if n < min_consecutive:
        return None

    for k in range(n, min_consecutive - 1, -1):
        span = list(window)[-k:]
        totals = [m.total_quote for m in span]
        if not all(totals[i] < totals[i + 1] for i in range(len(totals) - 1)):
            continue

        longs = [m.long_share() for m in span]
        if all(longs[i] < longs[i + 1] for i in range(len(longs) - 1)):
            return {"trend": "long", "length": k, "minutes": span}

        shorts = [m.short_share() for m in span]
        if all(shorts[i] < shorts[i + 1] for i in range(len(shorts) - 1)):
            return {"trend": "short", "length": k, "minutes": span}

    return None


def score_flow_window(minutes: Sequence[MinuteFlow]) -> float:
    """
    Rank score for a detected window: growth in total volume multiplied
    by growth in long share, first-vs-last. Larger = stronger combined
    volume+imbalance buildup. This is a simple ranking heuristic for
    sorting alerts, not a probability of continuation.
    """
    if not minutes:
        return 0.0
    first, last = minutes[0], minutes[-1]
    vol_factor = (last.total_quote / first.total_quote) if first.total_quote > 0 else (
        last.total_quote if last.total_quote > 0 else 0.0
    )
    eps = 1e-9
    share_factor = last.long_share() / (first.long_share() + eps)
    return vol_factor * share_factor


class TopNFlowTracker:
    """
    Stateful convenience wrapper: keeps a rolling per-symbol window of
    MinuteFlow and exposes the pure detection/scoring functions above.
    Useful for wiring into a live polling loop without re-implementing
    the bookkeeping each time.
    """

    def __init__(self, lookback: int = 5, min_consecutive: int = 2):
        self.lookback = lookback
        self.min_consecutive = min_consecutive
        self.windows: Dict[str, Deque[MinuteFlow]] = {}

    def push(self, symbol: str, flow: MinuteFlow) -> Optional[dict]:
        window = self.windows.setdefault(symbol, deque(maxlen=self.lookback))
        window.append(flow)
        return detect_trend_signal(window, self.min_consecutive)

    def top_movers(self, top_n: int = 10) -> List[tuple]:
        rows = []
        for symbol, window in self.windows.items():
            if len(window) < 2:
                continue
            minutes = list(window)
            score = score_flow_window([minutes[0], minutes[-1]])
            rows.append((symbol, score, minutes[0], minutes[-1]))
        rows.sort(key=lambda r: r[1], reverse=True)
        return rows[:top_n]

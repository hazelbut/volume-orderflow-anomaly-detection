"""
Bollinger-Band squeeze breakout detector and backtester.

Hypothesis: a period of contracting Bollinger Band width ("squeeze")
reflects falling realized volatility / indecision; when price then closes
above the upper band on a strong, high-volume candle while the medium-term
trend (moving average) is rising, that breakout has historically had
better follow-through odds than a random breakout, because it is backed
by both a volatility expansion and participation (volume).

This module is split into:
  - pure indicator functions (calc_bollinger_bands, calc_sma, ...)
  - a pure `detect_breakout` function usable on any OHLCV history
  - a simple vectorized-in-a-loop `Backtester` for offline research

None of this places orders; `Backtester` operates entirely on historical
candle arrays already in memory.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .candles import Candle
from .config import BBSqueezeBacktestConfig, BBSqueezeConfig


def calc_bollinger_bands(
    closes: Sequence[float], period: int = 20, std_mult: float = 2.0
) -> Tuple[float, float, float, float]:
    """
    Returns (mid, upper, lower, width_pct) for the trailing `period`
    closes. width_pct is (upper - lower) / mid, a scale-free measure of
    band width usable across symbols of very different price levels.
    """
    if len(closes) < period:
        c = closes[-1] if closes else 0.0
        return c, c, c, 0.0
    window = closes[-period:]
    mid = statistics.fmean(window)
    std = statistics.pstdev(window)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    width = (upper - lower) / mid if mid > 0 else 0.0
    return mid, upper, lower, width


def calc_sma(values: Sequence[float], period: int) -> float:
    """Simple moving average of the trailing `period` values."""
    if len(values) < period:
        return float(values[-1]) if values else 0.0
    return statistics.fmean(values[-period:])


def calc_average_volume(volumes: Sequence[float], period: int) -> float:
    if len(volumes) < period:
        return statistics.fmean(volumes) if volumes else 0.0
    return statistics.fmean(volumes[-period:])


def band_width_history(
    closes: Sequence[float], lookback: int, period: int, std_mult: float
) -> List[float]:
    """
    Reconstruct the last `lookback` historical band widths by repeatedly
    calling calc_bollinger_bands on shrinking trailing windows of
    `closes`. This is O(lookback * period) which is fine for research-
    scale backtests; a production version would maintain a rolling
    computation instead.
    """
    widths: List[float] = []
    n = len(closes)
    for k in range(lookback):
        end = n - k
        if end < period:
            break
        _, _, _, w = calc_bollinger_bands(closes[:end], period, std_mult)
        widths.append(w)
    return widths


@dataclass
class SqueezeBreakoutSignal:
    symbol: str
    close: float
    open: float
    bb_mid: float
    bb_upper: float
    bb_lower: float
    bb_width_pct: float
    avg_width_pct: float
    squeeze_strength: float  # width / avg_width; smaller = tighter squeeze
    sma_now: float
    sma_prev: float
    price_move_pct: float
    body_ratio: float
    volume_ratio: float


def detect_breakout(
    candles: Sequence[Candle], config: BBSqueezeConfig
) -> Optional[SqueezeBreakoutSignal]:
    """
    Evaluate the *last* candle in `candles` (oldest-first, closed candles)
    for a squeeze-breakout signal. Returns None if any condition fails.

    Conditions, in order:
      1. Close above the upper Bollinger Band computed on prior closes.
      2. Green candle with body >= body_ratio_min of the high-low range.
      3. Price move (open->close) >= min_breakout_move_pct.
      4. Moving average rising vs. trend_lookback candles ago, and price
         above the current moving average (trend confirmation).
      5. Band width contracted vs. its own recent average (the squeeze).
      6. Breakout candle's volume >= volume_multiplier x its own trailing
         average volume.
    """
    if len(candles) < config.bb_period + config.squeeze_lookback + config.trend_lookback + 2:
        return None

    signal_candle = candles[-1]
    prior_closes = [c.close for c in candles[:-1]]
    prior_volumes = [c.notional_volume for c in candles[:-1]]

    mid, upper, lower, width = calc_bollinger_bands(
        prior_closes, config.bb_period, config.bb_std
    )

    if signal_candle.close <= upper:
        return None
    if signal_candle.close <= signal_candle.open:
        return None

    rng = signal_candle.high - signal_candle.low
    body = signal_candle.close - signal_candle.open
    body_ratio = body / rng if rng > 0 else 0.0
    if body_ratio < config.body_ratio_min:
        return None

    price_move_pct = (signal_candle.close - signal_candle.open) / signal_candle.open * 100
    if price_move_pct < config.min_breakout_move_pct:
        return None

    sma_now = calc_sma(prior_closes, config.bb_period)
    sma_prev = calc_sma(prior_closes[: -config.trend_lookback], config.bb_period) \
        if len(prior_closes) > config.trend_lookback else sma_now
    if sma_now <= sma_prev:
        return None
    if signal_candle.close <= sma_now:
        return None

    widths = band_width_history(
        prior_closes, config.squeeze_lookback, config.bb_period, config.bb_std
    )
    if len(widths) < 5:
        return None
    avg_width = statistics.fmean(widths)
    squeeze_strength = width / avg_width if avg_width > 0 else 1.0
    if squeeze_strength > config.squeeze_ratio:
        return None

    avg_volume = calc_average_volume(prior_volumes, config.volume_period)
    volume_ratio = signal_candle.notional_volume / avg_volume if avg_volume > 0 else 0.0
    if volume_ratio < config.volume_multiplier:
        return None

    return SqueezeBreakoutSignal(
        symbol=signal_candle.symbol,
        close=signal_candle.close,
        open=signal_candle.open,
        bb_mid=mid,
        bb_upper=upper,
        bb_lower=lower,
        bb_width_pct=width * 100,
        avg_width_pct=avg_width * 100,
        squeeze_strength=squeeze_strength,
        sma_now=sma_now,
        sma_prev=sma_prev,
        price_move_pct=price_move_pct,
        body_ratio=body_ratio,
        volume_ratio=volume_ratio,
    )


@dataclass
class Trade:
    symbol: str
    entry_index: int
    exit_index: int
    entry_price: float
    exit_price: float
    stop_price: float
    pnl_pct: float
    exit_reason: str  # "STOP_LOSS" | "TRAIL_STOP" | "TIMEOUT"
    candles_held: int
    squeeze_strength: float
    volume_ratio: float


class Backtester:
    """
    Minimal single-symbol backtester for the squeeze-breakout strategy.

    Entry: next candle's open after a `detect_breakout` signal.
    Exit: whichever comes first of a trailing stop (which ratchets up
    from the initial fixed-percent stop as price makes new highs),
    a fixed take-profit at `take_profit_rr` times the initial risk, or a
    timeout after `max_hold_candles`.

    This is a simplified, illustrative backtest: it assumes fills exactly
    at open/stop prices with no slippage, fees, or partial fills, and it
    processes one symbol's candle history at a time (no cross-symbol
    capital allocation or portfolio-level risk).
    """

    def __init__(self, config: BBSqueezeBacktestConfig):
        self.config = config

    def run(self, candles: Sequence[Candle]) -> List[Trade]:
        cfg = self.config
        trades: List[Trade] = []
        n = len(candles)
        min_needed = cfg.bb_period + cfg.squeeze_lookback + cfg.trend_lookback + 2
        if n < min_needed + 2:
            return trades

        last_entry_index = -10**9
        i = min_needed

        while i < n - 1:
            if cfg.cooldown_candles > 0 and (i - last_entry_index) < cfg.cooldown_candles:
                i += 1
                continue

            window = candles[: i + 1]
            signal = detect_breakout(window, cfg)
            if signal is None:
                i += 1
                continue

            entry_index = i + 1
            entry_candle = candles[entry_index]
            entry_price = entry_candle.open
            if entry_price <= 0:
                i += 1
                continue

            stop_price = entry_price * (1 - cfg.stop_loss_pct)
            risk = entry_price - stop_price
            take_profit_price = (
                entry_price + risk * cfg.take_profit_rr if cfg.take_profit_rr > 0 else float("inf")
            )

            peak_price = entry_price
            trailing_stop = stop_price
            exit_price: Optional[float] = None
            exit_reason = "TIMEOUT"
            exit_index = min(entry_index + cfg.max_hold_candles, n - 1)

            for j in range(entry_index, min(entry_index + cfg.max_hold_candles, n)):
                cj = candles[j]
                if cj.high > peak_price:
                    peak_price = cj.high
                    candidate = peak_price * (1 - cfg.trailing_stop_pct)
                    if candidate > trailing_stop:
                        trailing_stop = candidate

                if cj.low <= trailing_stop:
                    exit_price = trailing_stop
                    exit_reason = "TRAIL_STOP" if trailing_stop > stop_price else "STOP_LOSS"
                    exit_index = j
                    break

                if cfg.take_profit_rr > 0 and cj.high >= take_profit_price:
                    exit_price = take_profit_price
                    exit_reason = "TAKE_PROFIT"
                    exit_index = j
                    break

            if exit_price is None:
                exit_price = candles[exit_index].close
                exit_reason = "TIMEOUT"

            pnl_pct = (exit_price - entry_price) / entry_price * 100

            trades.append(
                Trade(
                    symbol=entry_candle.symbol,
                    entry_index=entry_index,
                    exit_index=exit_index,
                    entry_price=entry_price,
                    exit_price=exit_price,
                    stop_price=stop_price,
                    pnl_pct=pnl_pct,
                    exit_reason=exit_reason,
                    candles_held=exit_index - entry_index,
                    squeeze_strength=signal.squeeze_strength,
                    volume_ratio=signal.volume_ratio,
                )
            )

            last_entry_index = entry_index
            i = exit_index + 1

        return trades


def summarize_trades(trades: Sequence[Trade]) -> Dict[str, float]:
    """Aggregate win rate / profit factor / average PnL over a trade list."""
    if not trades:
        return {
            "total_trades": 0, "win_rate_pct": 0.0, "total_pnl_pct": 0.0,
            "avg_pnl_pct": 0.0, "profit_factor": 0.0,
        }

    wins = [t for t in trades if t.pnl_pct > 0]
    losses = [t for t in trades if t.pnl_pct <= 0]
    total_pnl = sum(t.pnl_pct for t in trades)
    gross_win = sum(t.pnl_pct for t in wins)
    gross_loss = abs(sum(t.pnl_pct for t in losses))

    return {
        "total_trades": len(trades),
        "win_rate_pct": len(wins) / len(trades) * 100,
        "total_pnl_pct": total_pnl,
        "avg_pnl_pct": total_pnl / len(trades),
        "profit_factor": (gross_win / gross_loss) if gross_loss > 0 else float("inf"),
    }

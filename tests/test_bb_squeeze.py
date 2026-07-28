"""
Tests for orderflow_toolkit.bb_squeeze -- indicators, breakout detection,
and the backtester, all against small hand-constructed synthetic OHLCV
series (no network, no fixtures files).
"""
import math

import pytest

from orderflow_toolkit.bb_squeeze import (
    Backtester,
    band_width_history,
    calc_average_volume,
    calc_bollinger_bands,
    calc_sma,
    detect_breakout,
    summarize_trades,
)
from orderflow_toolkit.candles import Candle
from orderflow_toolkit.config import BBSqueezeBacktestConfig, BBSqueezeConfig


def make_candle(symbol, close, notional_volume, idx, open_=None, high=None, low=None):
    open_ = open_ if open_ is not None else close
    high = high if high is not None else close
    low = low if low is not None else close
    return Candle(
        symbol=symbol,
        open_time_ms=idx * 60_000,
        close_time_ms=idx * 60_000 + 59_999,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=notional_volume / close if close else 0.0,
        is_closed=True,
        quote_volume=notional_volume,
    )


def build_squeeze_scenario(leading_candles: int, breakout_close: float, breakout_high: float,
                            breakout_low: float, breakout_volume: float, trailing_closes=None):
    """
    Build a synthetic candle series: `leading_candles` candles that widen
    then contract (a genuine BB squeeze), followed by a strong high-volume
    breakout candle, optionally followed by trailing candles so a
    backtest position has room to resolve.
    """
    closes = []
    # Wider-swing segment (larger volatility -> wider bands earlier).
    wide_count = leading_candles - 5
    start = 90.0
    for k in range(wide_count):
        closes.append(start + 2.0 * k)
    # Tight segment (contracting volatility -> the squeeze).
    last = closes[-1]
    for k in range(1, 6):
        closes.append(last + 0.05 * k)

    candles = [make_candle("TESTUSDT", c, 1000.0, idx=i) for i, c in enumerate(closes)]

    breakout = make_candle(
        "TESTUSDT", breakout_close, breakout_volume, idx=len(candles),
        open_=closes[-1], high=breakout_high, low=breakout_low,
    )
    candles.append(breakout)

    if trailing_closes:
        base_open = breakout_close
        for k, c in enumerate(trailing_closes):
            candles.append(
                make_candle(
                    "TESTUSDT", c, 1000.0, idx=len(candles),
                    open_=base_open, high=max(base_open, c) * 1.01,
                    low=min(base_open, c) * 0.99,
                )
            )
            base_open = c

    return candles


SQUEEZE_CONFIG = BBSqueezeConfig(
    bb_period=5,
    bb_std=2.0,
    squeeze_lookback=5,
    squeeze_ratio=0.5,
    trend_lookback=2,
    volume_period=5,
    volume_multiplier=2.0,
    min_breakout_move_pct=0.5,
    body_ratio_min=0.3,
)


def test_calc_bollinger_bands_known_values():
    closes = [1.0, 2.0, 3.0, 4.0, 5.0]
    mid, upper, lower, width = calc_bollinger_bands(closes, period=5, std_mult=2.0)
    assert mid == pytest.approx(3.0)
    assert upper == pytest.approx(5.82842712, rel=1e-6)
    assert lower == pytest.approx(0.17157288, rel=1e-6)
    assert width == pytest.approx((upper - lower) / mid, rel=1e-9)


def test_calc_bollinger_bands_insufficient_history_returns_flat():
    mid, upper, lower, width = calc_bollinger_bands([5.0, 6.0], period=5, std_mult=2.0)
    assert mid == upper == lower == 6.0
    assert width == 0.0


def test_calc_sma_basic():
    assert calc_sma([1, 2, 3, 4, 5], period=5) == pytest.approx(3.0)
    assert calc_sma([1, 2, 3, 4, 5], period=3) == pytest.approx(4.0)


def test_calc_average_volume_basic():
    assert calc_average_volume([10, 20, 30], period=3) == pytest.approx(20.0)


def test_band_width_history_length_and_monotonic_contraction():
    # 14 prior closes: widening then squeezing, mirrors build_squeeze_scenario.
    candles = build_squeeze_scenario(
        leading_candles=14, breakout_close=112.0, breakout_high=112.2,
        breakout_low=106.1, breakout_volume=5000.0,
    )
    prior_closes = [c.close for c in candles[:-1]]
    widths = band_width_history(prior_closes, lookback=5, period=5, std_mult=2.0)
    assert len(widths) == 5
    # The most recent (squeezed) width should be the smallest of the five.
    assert widths[0] == min(widths)


def test_detect_breakout_fires_on_genuine_squeeze_and_breakout():
    candles = build_squeeze_scenario(
        leading_candles=13, breakout_close=110.0, breakout_high=110.2,
        breakout_low=104.1, breakout_volume=5000.0,
    )
    signal = detect_breakout(candles, SQUEEZE_CONFIG)
    assert signal is not None
    assert signal.symbol == "TESTUSDT"
    assert signal.squeeze_strength < SQUEEZE_CONFIG.squeeze_ratio
    assert signal.volume_ratio >= SQUEEZE_CONFIG.volume_multiplier
    assert signal.price_move_pct >= SQUEEZE_CONFIG.min_breakout_move_pct


def test_detect_breakout_none_without_squeeze():
    # Uniform volatility throughout (no contraction) -> current width is
    # not meaningfully narrower than the historical average -> no signal.
    closes = [90.0 + 2.0 * k for k in range(13)]
    candles = [make_candle("TESTUSDT", c, 1000.0, idx=i) for i, c in enumerate(closes)]
    breakout = make_candle(
        "TESTUSDT", closes[-1] + 6.0, 5000.0, idx=13,
        open_=closes[-1], high=closes[-1] + 6.2, low=closes[-1] - 0.5,
    )
    candles.append(breakout)
    assert detect_breakout(candles, SQUEEZE_CONFIG) is None


def test_detect_breakout_none_on_insufficient_history():
    candles = [make_candle("TESTUSDT", 100.0 + i, 1000.0, idx=i) for i in range(5)]
    assert detect_breakout(candles, SQUEEZE_CONFIG) is None


def test_detect_breakout_none_when_no_price_reaction():
    candles = build_squeeze_scenario(
        leading_candles=13, breakout_close=104.30, breakout_high=104.35,
        breakout_low=104.20, breakout_volume=5000.0,
    )
    # Breakout barely above prior close -> fails min_breakout_move_pct.
    assert detect_breakout(candles, SQUEEZE_CONFIG) is None


def test_backtester_produces_a_trade_and_resolves_it():
    candles = build_squeeze_scenario(
        leading_candles=14, breakout_close=112.0, breakout_high=112.2,
        breakout_low=106.1, breakout_volume=5000.0,
        trailing_closes=[112.8, 113.5, 114.5],
    )
    cfg = BBSqueezeBacktestConfig(
        **{f: getattr(SQUEEZE_CONFIG, f) for f in SQUEEZE_CONFIG.__dataclass_fields__},
        stop_loss_pct=0.05,
        take_profit_rr=0.0,
        trailing_stop_pct=0.5,
        max_hold_candles=3,
        cooldown_candles=0,
    )

    trades = Backtester(cfg).run(candles)

    assert len(trades) == 1
    trade = trades[0]
    assert trade.symbol == "TESTUSDT"
    assert trade.exit_reason in ("TIMEOUT", "TRAIL_STOP", "STOP_LOSS", "TAKE_PROFIT")
    assert trade.candles_held > 0

    stats = summarize_trades(trades)
    assert stats["total_trades"] == 1
    assert stats["total_pnl_pct"] == pytest.approx(trade.pnl_pct, rel=1e-9)


def test_backtester_no_trades_on_too_short_series():
    candles = [make_candle("TESTUSDT", 100.0 + i, 1000.0, idx=i) for i in range(5)]
    cfg = BBSqueezeBacktestConfig()
    trades = Backtester(cfg).run(candles)
    assert trades == []


def test_summarize_trades_empty_list():
    stats = summarize_trades([])
    assert stats["total_trades"] == 0
    assert stats["win_rate_pct"] == 0.0
    assert stats["total_pnl_pct"] == 0.0

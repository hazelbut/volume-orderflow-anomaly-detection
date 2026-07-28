#!/usr/bin/env python3
"""
Example: Bollinger-Band squeeze breakout detector + backtester on a
synthetic OHLCV series generated in-process (no network, no fixture
files, no exchange credentials).

Run: python examples/example_bb_squeeze_backtest.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orderflow_toolkit.bb_squeeze import Backtester, detect_breakout, summarize_trades
from orderflow_toolkit.candles import Candle
from orderflow_toolkit.config import BBSqueezeBacktestConfig


def make_candle(symbol, close, notional_volume, idx, open_=None, high=None, low=None):
    open_ = open_ if open_ is not None else close
    high = high if high is not None else close
    low = low if low is not None else close
    return Candle(
        symbol=symbol,
        open_time_ms=idx * 60_000,
        close_time_ms=idx * 60_000 + 59_999,
        open=open_, high=high, low=low, close=close,
        volume=notional_volume / close if close else 0.0,
        is_closed=True,
        quote_volume=notional_volume,
    )


def build_synthetic_squeeze_and_breakout_cycles(cycles: int = 4):
    """
    Build a repeating pattern of: widen -> squeeze -> high-volume
    breakout -> drift, several times over, to give the backtester
    several trade opportunities on one synthetic symbol.
    """
    candles = []
    price = 100.0
    idx = 0

    for _ in range(cycles):
        # Widening/noisy phase.
        for k in range(9):
            price += 2.0 if k % 2 == 0 else -1.0
            candles.append(make_candle("DEMOUSDT", price, 1000.0, idx=idx))
            idx += 1
        # Contracting/squeeze phase.
        for k in range(1, 6):
            price += 0.05
            candles.append(make_candle("DEMOUSDT", price, 1000.0, idx=idx))
            idx += 1
        # Breakout candle: big green body, high volume.
        breakout_open = price
        breakout_close = price + 6.0
        candles.append(
            make_candle(
                "DEMOUSDT", breakout_close, 6000.0, idx=idx,
                open_=breakout_open, high=breakout_close + 0.2, low=breakout_open - 0.5,
            )
        )
        idx += 1
        price = breakout_close
        # Drift phase after breakout, room for the position to resolve.
        for k in range(6):
            price += 0.8
            candles.append(
                make_candle(
                    "DEMOUSDT", price, 1000.0, idx=idx,
                    open_=price - 0.8, high=price + 0.3, low=price - 1.0,
                )
            )
            idx += 1

    return candles


def main():
    candles = build_synthetic_squeeze_and_breakout_cycles(cycles=4)

    cfg = BBSqueezeBacktestConfig(
        bb_period=5,
        bb_std=2.0,
        squeeze_lookback=5,
        squeeze_ratio=0.5,
        trend_lookback=2,
        volume_period=5,
        volume_multiplier=2.0,
        min_breakout_move_pct=0.5,
        body_ratio_min=0.3,
        stop_loss_pct=0.05,
        take_profit_rr=2.0,
        trailing_stop_pct=0.15,
        max_hold_candles=6,
        cooldown_candles=5,
    )

    trades = Backtester(cfg).run(candles)
    stats = summarize_trades(trades)

    print("=" * 60)
    print("BB squeeze breakout backtest -- synthetic example")
    print("=" * 60)
    print(f"Synthetic candles generated : {len(candles)}")
    print(f"Trades found                : {stats['total_trades']}")
    print(f"Win rate                    : {stats['win_rate_pct']:.1f}%")
    print(f"Total PnL                   : {stats['total_pnl_pct']:+.2f}%")
    print(f"Avg PnL / trade             : {stats['avg_pnl_pct']:+.2f}%")
    print(f"Profit factor               : {stats['profit_factor']:.2f}")
    print("-" * 60)
    for t in trades:
        print(
            f"  entry@{t.entry_index:>3} exit@{t.exit_index:>3} "
            f"pnl={t.pnl_pct:+6.2f}%  reason={t.exit_reason:<11} "
            f"squeeze={t.squeeze_strength:.2f} vol_ratio={t.volume_ratio:.1f}x"
        )
    print("=" * 60)
    print("Reminder: synthetic data, illustrative only -- not a backtest")
    print("of any real market and not indicative of future performance.")


if __name__ == "__main__":
    main()

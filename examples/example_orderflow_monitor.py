#!/usr/bin/env python3
"""
Example: top-N order-flow imbalance monitor on synthetic per-minute
buy/sell trade aggregates -- no network calls.

Run: python examples/example_orderflow_monitor.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orderflow_toolkit.orderflow_monitor import MinuteFlow, TopNFlowTracker


def build_synthetic_minutes():
    """
    Two symbols: one with a building long imbalance (rising total volume
    AND rising buy-side share each minute), one basically flat/noisy.
    """
    building_long = [
        MinuteFlow(0, buy_quote=60_000, sell_quote=40_000),   # total 100k, long 0.60
        MinuteFlow(1, buy_quote=110_000, sell_quote=60_000),  # total 170k, long 0.65
        MinuteFlow(2, buy_quote=200_000, sell_quote=70_000),  # total 270k, long 0.74
    ]
    flat_noise = [
        MinuteFlow(0, buy_quote=50_000, sell_quote=52_000),
        MinuteFlow(1, buy_quote=48_000, sell_quote=51_000),
        MinuteFlow(2, buy_quote=51_000, sell_quote=49_000),
    ]
    return {"BUILDUPUSDT": building_long, "FLATUSDT": flat_noise}


def main():
    tracker = TopNFlowTracker(lookback=5, min_consecutive=2)
    minutes_by_symbol = build_synthetic_minutes()

    print("=" * 60)
    print("Order-flow imbalance monitor -- synthetic example")
    print("=" * 60)

    for symbol, minutes in minutes_by_symbol.items():
        last_signal = None
        for flow in minutes:
            last_signal = tracker.push(symbol, flow)
        status = f"SIGNAL ({last_signal['trend']}, length={last_signal['length']})" \
            if last_signal else "no signal"
        print(f"{symbol:<12}: {status}")

    print("-" * 60)
    print("Top movers by combined volume-growth x share-growth score:")
    for symbol, score, first, last in tracker.top_movers(top_n=5):
        print(
            f"  {symbol:<12} score={score:6.2f}  "
            f"volume {first.total_quote:,.0f} -> {last.total_quote:,.0f}  "
            f"long_share {first.long_share():.2f} -> {last.long_share():.2f}"
        )
    print("=" * 60)
    print("Reminder: synthetic data, illustrative only.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Example: volume-spike detection on a synthetic candle series.

Runs entirely offline against generated data -- no network calls, no API
keys. Prints the resulting alert (or "no alert") so you can see the
detector's output shape.

Run: python examples/example_volume_spike.py
"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orderflow_toolkit.config import VolumeSpikeConfig
from orderflow_toolkit.volume_spike import evaluate_spike


def build_synthetic_series():
    """20 quiet minutes (small natural noise) followed by a volume spike
    with an accompanying price move -- the pattern the detector is
    designed to catch."""
    baseline_volumes = [98, 102, 99, 101, 100, 103, 97, 101, 99, 100]
    volumes = baseline_volumes * 2 + [1250.0]
    closes = [25.00 + 0.01 * (i % 3) for i in range(20)] + [25.85]
    return volumes, closes


def main():
    config = VolumeSpikeConfig(
        volume_lookback=10,
        volume_threshold=5.0,
        min_volume_usd=500,
        min_price_move_pct=1.0,
        zscore_threshold=2.0,
    )

    volumes, closes = build_synthetic_series()
    timestamp = datetime.now(timezone.utc)

    alert = evaluate_spike("DEMOUSDT", volumes, closes, config, timestamp=timestamp)

    print("=" * 60)
    print("Volume-spike detector -- synthetic example")
    print("=" * 60)
    print(f"Baseline volume (avg of trailing window): {sum(volumes[-11:-1]) / 10:.1f}")
    print(f"Current candle volume: {volumes[-1]:.1f}")
    print(f"Price move: {closes[-2]:.2f} -> {closes[-1]:.2f}")
    print("-" * 60)

    if alert is None:
        print("No alert: spike did not clear all detection thresholds.")
        return

    print(f"ALERT  symbol={alert.symbol}")
    print(f"  spike_ratio      : {alert.spike_ratio:.1f}x")
    print(f"  zscore           : {alert.zscore:.2f}")
    print(f"  price_change_pct : {alert.price_change_pct:+.2f}%")
    print(f"  quality          : {alert.quality.value}")
    print(f"  confidence       : {alert.confidence:.0%}")
    print("=" * 60)
    print("Reminder: this is illustrative/synthetic data, not a live signal.")


if __name__ == "__main__":
    main()

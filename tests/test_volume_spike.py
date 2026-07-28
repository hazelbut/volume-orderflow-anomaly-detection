"""Tests for orderflow_toolkit.volume_spike -- pure math, synthetic data only."""
from datetime import datetime

import pytest

from orderflow_toolkit.config import VolumeSpikeConfig
from orderflow_toolkit.volume_spike import (
    VolumeQuality,
    classify_volume_quality,
    compute_confidence,
    compute_spike_ratio,
    compute_zscore,
    evaluate_spike,
)


def test_compute_spike_ratio_basic():
    assert compute_spike_ratio(500.0, 100.0) == 5.0


def test_compute_spike_ratio_zero_average_is_safe():
    assert compute_spike_ratio(500.0, 0.0) == 0.0


def test_compute_zscore_flat_series_is_zero():
    values = [100.0] * 10
    assert compute_zscore(values) == 0.0


def test_compute_zscore_outlier_is_positive_and_large():
    # Baseline with a little natural noise (mean 100, small nonzero std)
    # so the z-score of a genuine outlier is well-defined and large.
    baseline = [98, 102, 99, 101, 100, 103, 97, 101, 99, 100]
    values = baseline + [1000.0]
    z = compute_zscore(values)
    assert z > 5.0


def test_compute_zscore_insufficient_history_returns_zero():
    assert compute_zscore([1.0, 2.0]) == 0.0


@pytest.mark.parametrize(
    "ratio,expected",
    [
        (1.0, VolumeQuality.NORMAL),
        (2.5, VolumeQuality.LOW_SPIKE),
        (4.0, VolumeQuality.MODERATE_SPIKE),
        (7.0, VolumeQuality.HIGH_SPIKE),
        (15.0, VolumeQuality.EXTREME_SPIKE),
    ],
)
def test_classify_volume_quality_buckets(ratio, expected):
    assert classify_volume_quality(ratio, zscore=1.0) == expected


def test_classify_volume_quality_sustained_pressure_overrides_bucket():
    # Several consecutive elevated candles should be flagged as sustained
    # pressure even though the instantaneous ratio alone would be MODERATE.
    recent = [3.5, 3.2, 4.0, 3.8]
    quality = classify_volume_quality(3.8, zscore=1.0, recent_ratios=recent)
    assert quality == VolumeQuality.SUSTAINED_PRESSURE


def test_compute_confidence_increases_with_ratio_and_zscore():
    low = compute_confidence(2.0, 1.0, VolumeQuality.LOW_SPIKE)
    high = compute_confidence(25.0, 12.0, VolumeQuality.EXTREME_SPIKE)
    assert 0.0 < low < high <= 0.99


def test_evaluate_spike_detects_synthetic_spike():
    config = VolumeSpikeConfig(
        volume_lookback=10,
        volume_threshold=3.0,
        min_volume_usd=500,
        min_price_move_pct=0.1,
        zscore_threshold=1.5,
    )
    # A noisy-but-quiet baseline (mean ~100, small nonzero std) repeated
    # twice, then one large spike with an accompanying price move.
    baseline = [98, 102, 99, 101, 100, 103, 97, 101, 99, 100]
    volumes = baseline + baseline + [900.0]
    closes = [10.0] * 20 + [10.5]

    alert = evaluate_spike("TESTUSDT", volumes, closes, config, timestamp=datetime(2026, 1, 1))

    assert alert is not None
    assert alert.symbol == "TESTUSDT"
    assert alert.spike_ratio == pytest.approx(9.0, rel=1e-6)
    assert alert.price_change_pct == pytest.approx(5.0, rel=1e-6)
    assert alert.quality in (VolumeQuality.HIGH_SPIKE, VolumeQuality.EXTREME_SPIKE)
    assert 0.0 < alert.confidence <= 0.99


def test_evaluate_spike_returns_none_below_threshold():
    config = VolumeSpikeConfig(volume_lookback=10, volume_threshold=5.0)
    volumes = [100.0] * 20 + [150.0]  # only 1.5x, well under threshold
    closes = [10.0] * 21

    assert evaluate_spike("TESTUSDT", volumes, closes, config) is None


def test_evaluate_spike_returns_none_without_price_move():
    config = VolumeSpikeConfig(
        volume_lookback=10, volume_threshold=3.0, min_price_move_pct=1.0, zscore_threshold=1.0
    )
    volumes = [100.0] * 20 + [900.0]
    closes = [10.0] * 21  # flat price, no reaction

    assert evaluate_spike("TESTUSDT", volumes, closes, config) is None


def test_evaluate_spike_returns_none_on_mismatched_lengths():
    config = VolumeSpikeConfig()
    assert evaluate_spike("X", [1.0, 2.0, 3.0], [1.0, 2.0], config) is None

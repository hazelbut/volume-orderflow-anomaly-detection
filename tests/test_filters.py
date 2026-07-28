"""Tests for orderflow_toolkit.filters -- pure functions, synthetic data only."""
from orderflow_toolkit.filters import (
    has_price_reaction,
    is_isolated_outlier,
    is_real_spike,
    is_statistically_significant,
    passes_liquidity_floor,
)


def test_is_statistically_significant_rejects_low_zscore():
    # Noisy series where the "spike" is barely above the mean -> low z.
    volumes = [95, 105, 98, 102, 97, 103, 100, 99, 101, 100, 101]
    ok, reason = is_statistically_significant(volumes, zscore_threshold=2.0)
    assert ok is False
    assert "significance" in reason


def test_is_statistically_significant_accepts_true_outlier():
    volumes = [100.0] * 20 + [900.0]
    ok, reason = is_statistically_significant(volumes, zscore_threshold=2.0)
    assert ok is True
    assert reason is None


def test_is_statistically_significant_insufficient_history():
    ok, reason = is_statistically_significant([1, 2, 3])
    assert ok is False
    assert "insufficient" in reason


def test_has_price_reaction_rejects_flat_price():
    closes = [100.0, 100.01]
    ok, reason = has_price_reaction(closes, min_price_move_pct=0.5)
    assert ok is False
    assert "too small" in reason


def test_has_price_reaction_accepts_real_move():
    closes = [100.0, 102.0]
    ok, reason = has_price_reaction(closes, min_price_move_pct=0.5)
    assert ok is True
    assert reason is None


def test_is_isolated_outlier_flags_no_buildup():
    volumes = [100.0] * 10 + [20.0, 900.0]
    ok, reason = is_isolated_outlier(volumes, spike_multiple=5.0, lookback=10)
    assert ok is True  # informational, not a hard reject
    assert reason is not None


def test_passes_liquidity_floor_rejects_dust_price():
    ok, reason = passes_liquidity_floor("XUSDT", price=1e-10, volume_usd=100_000)
    assert ok is False
    assert "price" in reason


def test_passes_liquidity_floor_rejects_low_volume():
    ok, reason = passes_liquidity_floor("XUSDT", price=1.0, volume_usd=100)
    assert ok is False
    assert "volume" in reason


def test_passes_liquidity_floor_rejects_blacklisted_symbol():
    ok, reason = passes_liquidity_floor(
        "BTCUPUSDT", price=1.0, volume_usd=100_000, blacklist_patterns=["UP", "DOWN"]
    )
    assert ok is False
    assert "blacklist" in reason


def test_passes_liquidity_floor_accepts_healthy_symbol():
    ok, reason = passes_liquidity_floor("BTCUSDT", price=60_000.0, volume_usd=1_000_000)
    assert ok is True
    assert reason is None


def test_is_real_spike_composite_short_circuits_on_significance():
    volumes = [100, 102, 98, 101, 99, 100, 103, 97, 100, 101, 105]
    closes = [10.0] * 10 + [10.5]
    ok, reason = is_real_spike(volumes, closes, zscore_threshold=3.0)
    assert ok is False


def test_is_real_spike_composite_passes_on_real_signal():
    volumes = [100.0] * 20 + [900.0]
    closes = [10.0] * 20 + [10.5]
    ok, reason = is_real_spike(volumes, closes, zscore_threshold=2.0, min_price_move_pct=1.0)
    assert ok is True
    assert reason is None

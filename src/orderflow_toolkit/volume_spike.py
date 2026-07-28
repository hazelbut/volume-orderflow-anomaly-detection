"""
Core volume-spike / anomaly detection math.

The hypothesis this module encodes: a candle whose traded volume is a
large multiple of its own recent trailing average, especially combined
with a statistically significant z-score and an accompanying price move,
is more likely to be driven by informed/aggressive order flow than by
noise -- and such flow has historically tended to precede or accompany
short-term directional moves.

All functions here are pure (no I/O, no exchange objects) so they can be
unit tested against small synthetic series. Network/exchange plumbing
lives in `binance_public.py` and `scanner_app.py`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional, Sequence

from .config import VolumeSpikeConfig


class VolumeQuality(str, Enum):
    """Coarse bucketing of how extreme a volume spike is."""

    NORMAL = "NORMAL"
    LOW_SPIKE = "LOW_SPIKE"          # 2x - 3x
    MODERATE_SPIKE = "MODERATE_SPIKE"  # 3x - 5x
    HIGH_SPIKE = "HIGH_SPIKE"        # 5x - 10x
    EXTREME_SPIKE = "EXTREME_SPIKE"  # 10x+
    SUSTAINED_PRESSURE = "SUSTAINED_PRESSURE"  # several elevated candles in a row


@dataclass
class VolumeAlert:
    """A single detected volume-spike event."""

    symbol: str
    timestamp: datetime
    current_volume: float
    average_volume: float
    spike_ratio: float
    zscore: float
    price: float
    price_change_pct: float
    quality: VolumeQuality
    confidence: float

    @property
    def volume_change_pct(self) -> float:
        return (self.spike_ratio - 1.0) * 100.0


def compute_spike_ratio(current_volume: float, average_volume: float) -> float:
    """current_volume / average_volume, guarding against a zero baseline."""
    if average_volume <= 0:
        return 0.0
    return current_volume / average_volume


def compute_zscore(values: Sequence[float]) -> float:
    """
    Z-score of the last element of `values` against the mean/stdev of the
    preceding elements. Returns 0.0 if there isn't enough history or the
    baseline has zero variance.
    """
    if len(values) < 5:
        return 0.0
    baseline = values[:-1]
    mean = sum(baseline) / len(baseline)
    variance = sum((v - mean) ** 2 for v in baseline) / len(baseline)
    std = math.sqrt(variance)
    if std == 0:
        return 0.0
    return (values[-1] - mean) / std


def classify_volume_quality(
    spike_ratio: float,
    zscore: float,
    recent_ratios: Optional[Sequence[float]] = None,
    sustained_threshold: float = 3.0,
    sustained_count: int = 4,
) -> VolumeQuality:
    """
    Bucket a spike by severity. `recent_ratios` (spike ratios of the last
    few candles, most recent last) is optional and, when supplied, is used
    to flag SUSTAINED_PRESSURE -- several consecutive elevated-volume
    candles, which reads differently than one isolated outlier.
    """
    if recent_ratios is not None and len(recent_ratios) >= sustained_count:
        tail = recent_ratios[-sustained_count:]
        if sum(1 for r in tail if r >= sustained_threshold) >= sustained_count - 1:
            return VolumeQuality.SUSTAINED_PRESSURE

    if spike_ratio >= 10.0:
        return VolumeQuality.EXTREME_SPIKE
    if spike_ratio >= 5.0:
        return VolumeQuality.HIGH_SPIKE
    if spike_ratio >= 3.0:
        return VolumeQuality.MODERATE_SPIKE
    if spike_ratio >= 2.0:
        return VolumeQuality.LOW_SPIKE
    return VolumeQuality.NORMAL


def compute_confidence(spike_ratio: float, zscore: float, quality: VolumeQuality) -> float:
    """
    Rough, illustrative confidence score in [0, 0.99] combining spike
    magnitude and statistical significance. This is a heuristic scoring
    function from the original research, not a calibrated probability --
    treat it as a ranking signal, not a win-rate estimate.
    """
    confidence = 0.5

    if spike_ratio >= 20.0:
        confidence += 0.35
    elif spike_ratio >= 10.0:
        confidence += 0.25
    elif spike_ratio >= 5.0:
        confidence += 0.15
    elif spike_ratio >= 3.0:
        confidence += 0.08

    if zscore >= 10.0:
        confidence += 0.25
    elif zscore >= 5.0:
        confidence += 0.15
    elif zscore >= 2.0:
        confidence += 0.05

    if quality == VolumeQuality.SUSTAINED_PRESSURE:
        confidence += 0.1

    return min(confidence, 0.99)


def evaluate_spike(
    symbol: str,
    volumes: Sequence[float],
    closes: Sequence[float],
    config: VolumeSpikeConfig,
    timestamp: Optional[datetime] = None,
) -> Optional[VolumeAlert]:
    """
    Evaluate whether the most recent candle in `volumes`/`closes` (same
    length, aligned, oldest-first) constitutes a volume-spike alert under
    `config`. Returns None if it does not qualify.

    This is the single entry point used by both the live scanner and the
    test suite -- it has no exchange or asyncio dependency.
    """
    if len(volumes) < 5 or len(volumes) != len(closes):
        return None

    current_volume = volumes[-1]
    baseline = volumes[:-1][-config.volume_lookback :]
    if not baseline:
        return None
    average_volume = sum(baseline) / len(baseline)

    spike_ratio = compute_spike_ratio(current_volume, average_volume)
    if spike_ratio < config.volume_threshold:
        return None

    if current_volume < config.min_volume_usd:
        return None

    price = closes[-1]
    prev_price = closes[-2] if len(closes) >= 2 else price
    price_change_pct = ((price / prev_price) - 1.0) * 100.0 if prev_price else 0.0
    if abs(price_change_pct) < config.min_price_move_pct:
        return None

    zscore = compute_zscore(list(volumes))
    if zscore < config.zscore_threshold:
        return None

    recent_ratios = [
        compute_spike_ratio(v, average_volume) for v in volumes[-4:]
    ]
    quality = classify_volume_quality(spike_ratio, zscore, recent_ratios)
    confidence = compute_confidence(spike_ratio, zscore, quality)

    return VolumeAlert(
        symbol=symbol,
        timestamp=timestamp or datetime.utcnow(),
        current_volume=current_volume,
        average_volume=average_volume,
        spike_ratio=spike_ratio,
        zscore=zscore,
        price=price,
        price_change_pct=price_change_pct,
        quality=quality,
        confidence=confidence,
    )

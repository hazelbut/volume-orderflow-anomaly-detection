"""
Configuration objects for the volume-spike scanner and the Bollinger-Band
squeeze detector.

All numeric thresholds here (spike multipliers, z-score cutoffs, squeeze
ratios, cooldowns, ...) are the *original research author's* tuned
starting points, carried over from private prototypes. They are provided
as illustrative defaults for you to re-tune against your own data and
risk tolerance -- they are not a guaranteed edge, and were tuned on a
specific (undisclosed) historical sample that will not generalize to all
market regimes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class Timeframe(str, Enum):
    """Candle timeframe, matching common exchange kline intervals."""

    MINUTE_1 = "1m"
    MINUTE_3 = "3m"
    MINUTE_5 = "5m"
    MINUTE_15 = "15m"
    HOUR_1 = "1h"

    @property
    def seconds(self) -> int:
        return {
            "1m": 60,
            "3m": 180,
            "5m": 300,
            "15m": 900,
            "1h": 3600,
        }[self.value]


@dataclass
class VolumeSpikeConfig:
    """
    Tuning knobs for the rolling-average volume-spike detector.

    volume_lookback:
        Number of prior closed candles averaged to form the baseline.
    volume_threshold:
        Spike fires when current_volume / average_volume >= this ratio.
    min_volume_usd:
        Floor on the notional (quote-currency) volume of the triggering
        candle, to suppress spikes on illiquid/near-zero-volume symbols.
    min_price_move_pct:
        Minimum absolute price change (%) required alongside the volume
        spike -- pure volume with no price reaction is a common false
        positive (e.g. a single large resting order getting swept).
    alert_cooldown_seconds:
        Minimum time between repeat alerts for the same symbol, to avoid
        flooding on a sustained volume regime.
    zscore_threshold:
        Minimum statistical z-score (vs. the lookback window) required
        for a spike to be considered significant.
    """

    volume_lookback: int = 70
    volume_threshold: float = 5.0
    min_volume_usd: float = 50_000.0
    min_price_move_pct: float = 0.3
    alert_cooldown_seconds: int = 300
    zscore_threshold: float = 2.0

    # Symbol patterns to exclude by default (leveraged/wrapped tokens tend
    # to produce noisy, non-comparable volume behaviour).
    blacklist_patterns: List[str] = field(
        default_factory=lambda: ["UP", "DOWN", "BULL", "BEAR"]
    )


# Illustrative per-timeframe presets -- starting points only, not tuned
# for any specific venue or period. Shorter timeframes need a tighter
# cooldown and a higher spike multiplier because random noise is larger
# relative to the mean at small sample sizes.
TIMEFRAME_PRESETS: Dict[str, VolumeSpikeConfig] = {
    "1m": VolumeSpikeConfig(
        volume_lookback=70, volume_threshold=5.0,
        min_volume_usd=50_000, min_price_move_pct=0.3,
        alert_cooldown_seconds=300,
    ),
    "5m": VolumeSpikeConfig(
        volume_lookback=70, volume_threshold=5.0,
        min_volume_usd=150_000, min_price_move_pct=0.7,
        alert_cooldown_seconds=300,
    ),
    "15m": VolumeSpikeConfig(
        volume_lookback=70, volume_threshold=4.5,
        min_volume_usd=250_000, min_price_move_pct=1.0,
        alert_cooldown_seconds=600,
    ),
    "1h": VolumeSpikeConfig(
        volume_lookback=70, volume_threshold=4.0,
        min_volume_usd=500_000, min_price_move_pct=1.5,
        alert_cooldown_seconds=1800,
    ),
}


@dataclass
class BBSqueezeConfig:
    """
    Tuning knobs for the Bollinger-Band squeeze breakout detector.

    bb_period / bb_std:
        Bollinger Band lookback period and standard-deviation multiplier.
    squeeze_lookback:
        Number of prior bands used to compute the "average width" that
        the current band width is compared against.
    squeeze_ratio:
        A squeeze is flagged when current band width < squeeze_ratio *
        average width over squeeze_lookback candles (i.e. bands have
        visibly narrowed).
    trend_lookback:
        Candles back to compare the moving average against, to confirm
        the moving average itself is rising (trend filter).
    volume_period / volume_multiplier:
        Breakout candle's notional volume must exceed volume_multiplier
        times the average of the trailing volume_period candles.
    min_breakout_move_pct:
        Minimum candle body move (%) required to treat a close above the
        upper band as a genuine breakout rather than noise.
    body_ratio_min:
        Minimum fraction of the candle's high-low range that must be
        "body" (close - open), filtering out long-wick indecision bars.
    """

    bb_period: int = 20
    bb_std: float = 2.0
    squeeze_lookback: int = 50
    squeeze_ratio: float = 0.70
    trend_lookback: int = 3
    volume_period: int = 20
    volume_multiplier: float = 2.0
    min_breakout_move_pct: float = 0.5
    body_ratio_min: float = 0.40


@dataclass
class BBSqueezeBacktestConfig(BBSqueezeConfig):
    """Extends BBSqueezeConfig with position-management parameters for
    the backtester (stop loss / take profit / trailing stop / max hold)."""

    stop_loss_pct: float = 0.05
    take_profit_rr: float = 2.0  # reward:risk multiple, 0 disables fixed TP
    trailing_stop_pct: float = 0.15
    max_hold_candles: int = 200
    cooldown_candles: int = 20

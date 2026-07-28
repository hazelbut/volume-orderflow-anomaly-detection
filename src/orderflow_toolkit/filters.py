"""
Secondary filters to cut down false positives from the raw volume-spike
detector in `volume_spike.py`.

A raw "volume >= Nx average" rule alone tends to fire on things that
aren't tradeable anomalies: a single resting order getting swept with no
follow-through, one massive outlier candle in an otherwise dead history,
or a token that is illiquid/near-worthless. These filters are independent,
composable, pure functions -- pass or fail, plus a human-readable reason
string for logging.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple


def is_statistically_significant(
    volumes: Sequence[float], zscore_threshold: float = 2.0, lookback: int = 20
) -> Tuple[bool, Optional[str]]:
    """
    Reject spikes that aren't a real statistical outlier vs. recent
    history (as opposed to merely exceeding a fixed multiplier, which can
    be true even in a noisy/high-variance series).
    """
    if len(volumes) < 10:
        return False, "insufficient history"

    baseline = volumes[:-1][-lookback:]
    if len(baseline) < 5:
        return True, None  # not enough history to judge; don't block

    mean = sum(baseline) / len(baseline)
    variance = sum((v - mean) ** 2 for v in baseline) / len(baseline)
    std = math.sqrt(variance)
    if std <= 0:
        return True, None

    zscore = (volumes[-1] - mean) / std
    if zscore < zscore_threshold:
        return False, f"low statistical significance (z={zscore:.1f})"
    return True, None


def has_price_reaction(
    closes: Sequence[float], min_price_move_pct: float
) -> Tuple[bool, Optional[str]]:
    """
    Reject spikes with no accompanying price movement -- large volume
    with a flat close is often a wash trade, a liquidation absorbed
    by resting liquidity, or an exchange data artifact rather than
    directional order flow.
    """
    if len(closes) < 2:
        return True, None
    change_pct = abs((closes[-1] - closes[-2]) / closes[-2] * 100) if closes[-2] else 0.0
    if change_pct < min_price_move_pct:
        return False, f"price move too small ({change_pct:.2f}%)"
    return True, None


def is_isolated_outlier(
    volumes: Sequence[float], spike_multiple: float = 5.0, lookback: int = 10
) -> Tuple[bool, Optional[str]]:
    """
    Flag (as a warning, not necessarily a reject) whether the current
    volume looks like a single isolated outlier vs. part of a build-up --
    i.e. the previous candle was itself unremarkable. Isolated single-bar
    spikes are more prone to being one large order rather than sustained
    flow.
    """
    if len(volumes) < lookback + 2:
        return True, None
    prev = volumes[-2]
    baseline = volumes[:-2][-lookback:]
    if not baseline:
        return True, None
    baseline_mean = sum(baseline) / len(baseline)
    if prev < baseline_mean * (spike_multiple / 3):
        return True, "isolated single-candle spike (no build-up)"
    return True, None


def passes_liquidity_floor(
    symbol: str,
    price: float,
    volume_usd: float,
    min_volume_usd: float = 10_000.0,
    min_price: float = 1e-8,
    blacklist_patterns: Optional[Sequence[str]] = None,
) -> Tuple[bool, Optional[str]]:
    """
    Basic sanity/liquidity gate: exclude dust-priced symbols, symbols
    matching a blacklist (e.g. leveraged tokens, which have volume
    behaviour that isn't comparable to spot/perp instruments), and
    below-floor notional volume.
    """
    blacklist_patterns = blacklist_patterns or []
    if any(pattern in symbol for pattern in blacklist_patterns):
        return False, "symbol matches blacklist pattern"
    if price < min_price:
        return False, "price below minimum floor"
    if volume_usd < min_volume_usd:
        return False, "volume below minimum floor"
    return True, None


def is_real_spike(
    volumes: Sequence[float],
    closes: Sequence[float],
    zscore_threshold: float = 2.0,
    min_price_move_pct: float = 0.3,
    lookback: int = 20,
) -> Tuple[bool, Optional[str]]:
    """
    Convenience composite: run the statistical-significance and
    price-reaction filters together, short-circuiting on the first
    failure. Mirrors the combined check used by the live scanner.
    """
    ok, reason = is_statistically_significant(volumes, zscore_threshold, lookback)
    if not ok:
        return ok, reason
    ok, reason = has_price_reaction(closes, min_price_move_pct)
    if not ok:
        return ok, reason
    return True, None

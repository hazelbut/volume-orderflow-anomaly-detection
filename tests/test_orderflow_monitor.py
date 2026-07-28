"""Tests for orderflow_toolkit.orderflow_monitor -- pure aggregation/detection logic."""
from orderflow_toolkit.orderflow_monitor import (
    MinuteFlow,
    TopNFlowTracker,
    aggregate_trades,
    detect_trend_signal,
    score_flow_window,
)


def make_trade(price: float, qty: float, is_buyer_maker: bool) -> dict:
    return {"p": str(price), "q": str(qty), "m": is_buyer_maker}


def test_aggregate_trades_splits_buy_and_sell():
    trades = [
        make_trade(10.0, 5.0, is_buyer_maker=False),  # taker buy -> buy_quote
        make_trade(10.0, 3.0, is_buyer_maker=True),   # taker sell -> sell_quote
    ]
    flow = aggregate_trades(1000, trades)
    assert flow.buy_quote == 50.0
    assert flow.sell_quote == 30.0
    assert flow.total_quote == 80.0


def test_minute_flow_shares():
    flow = MinuteFlow(minute_ts=0, buy_quote=75.0, sell_quote=25.0)
    assert flow.long_share() == 0.75
    assert flow.short_share() == 0.25


def test_minute_flow_shares_zero_volume_is_safe():
    flow = MinuteFlow(minute_ts=0)
    assert flow.long_share() == 0.0
    assert flow.short_share() == 0.0


def test_detect_trend_signal_long_buildup():
    window = [
        MinuteFlow(0, buy_quote=50, sell_quote=50),   # total 100, long 0.50
        MinuteFlow(1, buy_quote=90, sell_quote=60),   # total 150, long 0.60
        MinuteFlow(2, buy_quote=160, sell_quote=40),  # total 200, long 0.80
    ]
    signal = detect_trend_signal(window, min_consecutive=2)
    assert signal is not None
    assert signal["trend"] == "long"
    assert signal["length"] == 3


def test_detect_trend_signal_short_buildup():
    window = [
        MinuteFlow(0, buy_quote=50, sell_quote=50),
        MinuteFlow(1, buy_quote=40, sell_quote=90),
        MinuteFlow(2, buy_quote=20, sell_quote=160),
    ]
    signal = detect_trend_signal(window, min_consecutive=2)
    assert signal is not None
    assert signal["trend"] == "short"


def test_detect_trend_signal_none_when_volume_not_monotonic():
    # Total volume strictly decreasing at every step -> no consecutive
    # increasing run of any length exists, so no signal can be found.
    window = [
        MinuteFlow(0, buy_quote=90, sell_quote=10),  # total 100
        MinuteFlow(1, buy_quote=40, sell_quote=20),  # total 60
        MinuteFlow(2, buy_quote=20, sell_quote=10),  # total 30
    ]
    assert detect_trend_signal(window, min_consecutive=2) is None


def test_detect_trend_signal_none_with_too_short_window():
    window = [MinuteFlow(0, buy_quote=50, sell_quote=50)]
    assert detect_trend_signal(window, min_consecutive=2) is None


def test_score_flow_window_rewards_volume_and_share_growth():
    first = MinuteFlow(0, buy_quote=50, sell_quote=50)   # total 100, long 0.5
    last = MinuteFlow(1, buy_quote=180, sell_quote=20)   # total 200, long 0.9
    score = score_flow_window([first, last])
    assert score > 2.0  # both volume (2x) and share (1.8x) grew


def test_score_flow_window_empty_is_zero():
    assert score_flow_window([]) == 0.0


def test_topn_flow_tracker_push_and_top_movers():
    tracker = TopNFlowTracker(lookback=5, min_consecutive=2)
    signal = None
    for buy, sell in [(50, 50), (90, 60), (160, 40)]:
        signal = tracker.push("BTCUSDT", MinuteFlow(0, buy_quote=buy, sell_quote=sell))

    assert signal is not None
    assert signal["trend"] == "long"

    movers = tracker.top_movers(top_n=5)
    assert len(movers) == 1
    assert movers[0][0] == "BTCUSDT"

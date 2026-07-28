# Volume & Order-Flow Anomaly Detection Toolkit

A research toolkit for detecting abnormal trading volume and order-flow
imbalances in crypto markets in real time, plus a Bollinger-Band squeeze
breakout detector/backtester as a related volatility-contraction technique.

## Disclaimer

**This is a research and educational project, not investment advice.**

- Nothing in this repository places, modifies, or cancels orders on any
  exchange. There is no account/authentication code anywhere in this
  codebase -- every network call is to a public, unauthenticated
  market-data endpoint (public REST klines/tickers/aggregated trades,
  public WebSocket ticker/kline streams).
- The backtester (`bb_squeeze.Backtester`) is a simplified, offline
  research tool. It assumes fills exactly at open/stop prices with no
  slippage, fees, partial fills, or funding costs, and it evaluates one
  symbol's history at a time with no portfolio-level risk management.
  **Backtested performance is not indicative of future results.**
- All numeric thresholds (spike multipliers, z-score cutoffs, squeeze
  ratios, stop/target percentages, cooldowns, ...) are illustrative
  starting points carried over from earlier private research prototypes.
  They are not a guaranteed edge, were not tuned on any disclosed
  historical sample, and should be re-validated against your own data
  before being used for anything beyond experimentation.
- Do not deploy anything here against real capital without independent
  testing, risk controls, and an understanding of the limitations below.

## Hypothesis

Two related ideas, both grounded in market microstructure intuition
rather than any proprietary signal:

1. **Volume anomalies precede or accompany informed order flow.** A
   candle whose traded volume is a large, statistically significant
   multiple of its own recent trailing average -- especially when paired
   with an actual price reaction -- is more likely to reflect aggressive,
   informed participation (a large buyer/seller working through
   liquidity) than random noise. Sustained multi-candle volume buildup,
   and a rising share of aggressor-side buy (or sell) volume over
   consecutive minutes, are treated as a stronger version of the same
   signal than a single-candle spike.
2. **Volatility contraction ("squeeze") often precedes expansion.** When
   Bollinger Band width contracts well below its own recent average, the
   market is in a period of unusually low realized volatility. A
   subsequent high-volume, strong-bodied breakout above the upper band,
   confirmed by a rising medium-term moving average, has historically
   been treated by technical traders as a higher-conviction entry than a
   breakout with no preceding contraction.

Both hypotheses are widely discussed in retail technical-analysis
circles; nothing here claims to be a novel or proprietary discovery, and
neither is validated in this repository against real historical data
(see Limitations).

## Method

### Data sources (all public, unauthenticated)

- REST: exchange instrument metadata, OHLCV klines, 24h tickers,
  aggregated public trades (`src/orderflow_toolkit/binance_public.py`).
- WebSocket: public combined kline streams
  (`<symbol>@kline_<interval>`), chunked across multiple connections for
  large symbol universes.

### Detection algorithms

- **Volume-spike ratio** (`volume_spike.compute_spike_ratio`): current
  candle notional volume divided by the mean of the trailing
  `volume_lookback` closed candles.
- **Z-score** (`volume_spike.compute_zscore`): current volume expressed
  in standard deviations above the trailing baseline mean, used to
  reject spikes that exceed the ratio threshold but aren't actually
  statistically unusual in a high-variance series.
- **Quality classification** (`volume_spike.classify_volume_quality`):
  buckets a spike (NORMAL / LOW / MODERATE / HIGH / EXTREME /
  SUSTAINED_PRESSURE) by ratio magnitude, with a separate bucket for
  several consecutive elevated-volume candles rather than one outlier.
- **Composite filters** (`filters.py`): statistical-significance check,
  minimum-price-reaction check, liquidity/blacklist floor -- independent,
  composable, pass/fail-with-reason functions layered on top of the raw
  ratio to cut down false positives.
- **Order-flow imbalance** (`orderflow_monitor.py`): aggregates public
  trade prints into per-minute aggressor-side buy/sell notional volume,
  then flags symbols where total volume *and* the buy-side (or sell-side)
  share are both monotonically increasing over several consecutive
  minutes -- a proxy for building directional pressure beyond a single
  candle.
- **Bollinger-Band squeeze breakout** (`bb_squeeze.py`): band width
  contraction vs. its own historical average ("squeeze"), combined with a
  rising moving average, a strong-bodied green breakout candle above the
  upper band, and a volume-confirmed breakout candle.

### Backtesting

`bb_squeeze.Backtester` walks a single symbol's candle history bar by
bar, enters at the next candle's open after a breakout signal, and exits
on whichever comes first of a ratcheting trailing stop, a fixed
take-profit multiple of initial risk, or a max holding period timeout.

## Data & Results

All figures below are from the bundled `examples/` scripts run against
**synthetic, in-process generated data** (no historical market data is
shipped with or downloaded by this repository). They demonstrate that the
code runs and produces sane output shapes -- they are not a claim about
real-market performance.

### `examples/example_volume_spike.py`

Synthetic series: 20 "quiet" minutes with small natural noise around a
mean volume of 100, followed by one candle at 12.5x that baseline with a
+3.36% price move.

```
Baseline volume (avg of trailing window): 100.0
Current candle volume: 1250.0
Price move: 25.01 -> 25.85
------------------------------------------------------------
ALERT  symbol=DEMOUSDT
  spike_ratio      : 12.5x
  zscore           : 663.95
  price_change_pct : +3.36%
  quality          : EXTREME_SPIKE
  confidence       : 99%
```

(The z-score is very large here because the synthetic baseline noise is
deliberately tiny relative to the spike, to make the example legible --
real market volume baselines are considerably noisier, and z-scores of
this magnitude would not be typical.)

### `examples/example_bb_squeeze_backtest.py`

Synthetic series: 4 repeated cycles of widen -> squeeze -> high-volume
breakout -> drift (84 candles total), run through `Backtester` with
illustrative parameters (5-period BB, 2.0 std, 50% squeeze ratio, 2x
volume confirmation, 5% stop, 2R take profit, 15% trailing stop):

```
Synthetic candles generated : 84
Trades found                : 4
Win rate                    : 100.0%
Total PnL                   : +18.90%
Avg PnL / trade             : +4.73%
Profit factor               : inf
------------------------------------------------------------
  entry@ 15 exit@ 21 pnl= +6.06%  reason=TIMEOUT     squeeze=0.12 vol_ratio=6.0x
  entry@ 36 exit@ 42 pnl= +5.26%  reason=TIMEOUT     squeeze=0.12 vol_ratio=6.0x
  entry@ 57 exit@ 63 pnl= +4.65%  reason=TIMEOUT     squeeze=0.12 vol_ratio=6.0x
  entry@ 78 exit@ 83 pnl= +2.94%  reason=TIMEOUT     squeeze=0.12 vol_ratio=6.0x
```

The 100% win rate here is an artifact of the synthetic generator (every
cycle is constructed to contain exactly one clean breakout that drifts
upward afterward) -- it says nothing about the strategy's real-market
win rate. See Limitations.

### `examples/example_orderflow_monitor.py`

Two synthetic symbols: one with a clear building long imbalance, one
"flat/noisy" control:

```
BUILDUPUSDT : SIGNAL (long, length=3)
FLATUSDT    : SIGNAL (long, length=2)
------------------------------------------------------------
Top movers by combined volume-growth x share-growth score:
  BUILDUPUSDT  score=  3.33  volume 100,000 -> 270,000  long_share 0.60 -> 0.74
  FLATUSDT     score=  1.02  volume 102,000 -> 100,000  long_share 0.49 -> 0.51
```

Note that the "flat/noisy" control still produced a (weak, length-2,
low-score) signal -- a concrete, reproducible illustration of the false
positives discussed below: any monotonic-increase detector will
occasionally fire on short windows of ordinary noise. This is why the
tracker also reports a `length` and a ranking `score`, so short/weak
detections can be filtered out or de-prioritized downstream.

## Limitations

- **False positives are common and not independently measured here.**
  None of the detectors in this repository have been backtested against
  real historical market data to establish a false-positive rate,
  precision, or recall. The synthetic examples above are illustrations of
  mechanics, not performance validation.
- **No slippage, fee, funding, or liquidity modeling.** The backtester
  assumes perfect fills at stated prices; real execution against a live
  order book (especially on lower-liquidity symbols, which is exactly
  where volume spikes are most dramatic in relative terms) would face
  slippage and partial fills that are not modeled at all.
- **Single-venue scope.** All data sources here are Binance's public
  endpoints. Volume/order-flow behavior is venue-specific; none of this
  generalizes automatically to other exchanges or to aggregated
  cross-venue volume.
- **Selection/survivorship bias risk in any real backtest.** If you point
  this backtester at real historical data, be careful about symbol
  universe selection (e.g. "top N by current volume" implicitly excludes
  symbols that were delisted or lost liquidity) and about in-sample
  parameter tuning -- the default thresholds here were not tuned against
  any disclosed out-of-sample dataset.
- **Simplified position management.** One position per symbol, no
  portfolio-level sizing, correlation, or exposure limits across
  simultaneously-alerting symbols (which volume-spike scanners often
  produce in clusters during broad market moves).
- **Heuristic, uncalibrated confidence/scoring.** `compute_confidence`
  and `score_flow_window` are ranking heuristics carried over from the
  original research, not calibrated probabilities of continuation.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt

# Run the test suite (synthetic data only, no network required)
pytest

# Run the illustrative examples (synthetic data, no network required)
python examples/example_volume_spike.py
python examples/example_bb_squeeze_backtest.py
python examples/example_orderflow_monitor.py

# Run the live scanner against Binance's public endpoints (network required)
python -m orderflow_toolkit.scanner_app --interval 1m --max-symbols 50
```

## Project layout

```
src/orderflow_toolkit/
  config.py             Tunable detection/backtest configuration objects
  candles.py             Candle + rolling CandleBuffer data structures
  volume_spike.py        Core spike-ratio / z-score / quality / confidence math
  filters.py              False-positive-suppression filters
  orderflow_monitor.py    Top-N buy/sell imbalance monitor
  bb_squeeze.py           BB squeeze indicators, breakout detector, backtester
  binance_public.py       Public-endpoints-only REST/WebSocket client
  scanner_app.py          Illustrative live scanner orchestrator (network I/O)
tests/                    pytest suite, synthetic data only
examples/                 Runnable examples against synthetic data
```

## License

MIT -- see [LICENSE](LICENSE).

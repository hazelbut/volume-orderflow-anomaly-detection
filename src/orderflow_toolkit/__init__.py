"""
orderflow_toolkit
==================

Research toolkit for detecting real-time volume-spike and order-flow
anomalies in crypto markets, plus a Bollinger-Band squeeze breakout
detector/backtester as a related technique.

Everything in this package talks to PUBLIC, unauthenticated market-data
endpoints only (REST klines/tickers, WebSocket ticker/kline streams).
There is no order-placement, account, or authenticated-endpoint code
anywhere in this package -- it is detection/research only.

This is a research/educational toolkit, not investment advice. See the
top-level README for the full disclaimer, methodology, and limitations.
"""

__version__ = "0.1.0"

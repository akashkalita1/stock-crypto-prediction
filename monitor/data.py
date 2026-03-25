"""Monitor-specific OHLCV ingestion helpers."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

from data.ingestion import fetch_ohlcv
from monitor.config import infer_lookback_days, normalize_asset_type, normalize_interval


def _utc_date_string(days_back: int) -> str:
    return (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")


def fetch_monitor_ohlcv(
    ticker: str,
    interval: str,
    asset_type: str | None = None,
    lookback_days: int | None = None,
) -> pd.DataFrame:
    """Fetch history for the monitor while respecting crypto's 24/7 calendar."""

    normalized_interval = normalize_interval(interval)
    normalized_asset = normalize_asset_type(asset_type, ticker)
    days_back = lookback_days or infer_lookback_days(normalized_interval, normalized_asset)
    start = _utc_date_string(days_back)
    end = datetime.utcnow().strftime("%Y-%m-%d")

    if normalized_asset == "stock":
        return fetch_ohlcv(ticker, start, end, interval=normalized_interval)

    df = yf.download(
        ticker,
        start=start,
        end=end,
        interval=normalized_interval,
        progress=False,
        auto_adjust=False,
    )
    if df.empty:
        raise ValueError(
            f"No monitor data returned for ticker '{ticker}' at interval '{normalized_interval}'."
        )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(0)
    expected = ["Open", "High", "Low", "Close", "Volume"]
    df = df[expected].copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.sort_index(inplace=True)
    return df

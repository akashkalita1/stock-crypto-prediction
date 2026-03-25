"""
Data ingestion module.
Fetches historical OHLCV price data for any ticker symbol using yfinance.
"""

import pandas as pd
import yfinance as yf


INTRADAY_LIMITS = {
    "1m": 7, "2m": 7, "5m": 60, "15m": 60,
    "30m": 60, "60m": 730, "90m": 60, "1h": 730,
}


def fetch_ohlcv(ticker: str, start: str, end: str, interval: str = "1d") -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance at the given *interval*.

    Args:
        ticker:   Yahoo Finance symbol (e.g. "AAPL", "BTC-USD", "ETH-USD").
        start:    Start date string in YYYY-MM-DD format.
        end:      End date string in YYYY-MM-DD format.
        interval: Bar size — "1d" (default), "1h", "5m", etc.

    Returns:
        DataFrame with columns [Open, High, Low, Close, Volume] and a
        DatetimeIndex (always tz-naive).

    Raises:
        ValueError: If the date range exceeds yfinance limits for intraday
            intervals, or if no data is returned.
    """
    if interval in INTRADAY_LIMITS:
        max_days = INTRADAY_LIMITS[interval]
        requested_days = (pd.Timestamp(end) - pd.Timestamp(start)).days
        if requested_days > max_days:
            raise ValueError(
                f"Interval '{interval}' only supports {max_days} days of "
                f"history. You requested {requested_days} days. Shorten "
                f"your date range."
            )

    print(f"[data] Downloading {ticker} from {start} to {end} (interval={interval}) ...")
    df = yf.download(ticker, start=start, end=end, interval=interval, progress=False)

    if df.empty:
        raise ValueError(
            f"No data returned for ticker '{ticker}' between {start} and {end}. "
            "Check that the symbol is valid and the date range is reasonable."
        )

    # yfinance may return a MultiIndex when a single ticker is passed;
    # flatten it so column access is straightforward.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel("Ticker")

    expected = ["Open", "High", "Low", "Close", "Volume"]
    df = df[expected].copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.sort_index(inplace=True)

    print(f"[data] Received {len(df)} rows for {ticker}.")
    return df

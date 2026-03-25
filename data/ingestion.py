"""
Data ingestion module.
Fetches historical OHLCV price data for any ticker symbol using yfinance.
"""

import pandas as pd
import yfinance as yf


def fetch_ohlcv(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download daily OHLCV data from Yahoo Finance.

    Args:
        ticker: Yahoo Finance symbol (e.g. "AAPL", "BTC-USD", "ETH-USD").
        start:  Start date string in YYYY-MM-DD format.
        end:    End date string in YYYY-MM-DD format.

    Returns:
        DataFrame with columns [Open, High, Low, Close, Volume] and a
        DatetimeIndex.

    Raises:
        ValueError: If no data is returned for the given ticker / range.
    """
    print(f"[data] Downloading {ticker} from {start} to {end} ...")
    df = yf.download(ticker, start=start, end=end, progress=False)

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
    df.sort_index(inplace=True)

    print(f"[data] Received {len(df)} rows for {ticker}.")
    return df

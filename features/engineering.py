"""
Feature engineering module.
Computes technical indicators on top of raw OHLCV data:
  - Simple Moving Averages (SMA)
  - Daily volatility (rolling standard deviation of returns)
  - Relative Strength Index (RSI)
"""

import pandas as pd
import numpy as np


def add_rolling_averages(df: pd.DataFrame, windows: list[int] = [7, 30]) -> pd.DataFrame:
    """Add Simple Moving Average columns for each window size."""
    for w in windows:
        df[f"SMA_{w}"] = df["Close"].rolling(window=w).mean()
    return df


def add_volatility(df: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    """Add a Volatility column: rolling std of daily log returns."""
    log_returns = np.log(df["Close"] / df["Close"].shift(1))
    df["Volatility"] = log_returns.rolling(window=window).std()
    return df


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Add an RSI (Relative Strength Index) column.

    Uses the standard smoothed (exponential) moving average approach:
      RSI = 100 - 100 / (1 + RS)
    where RS = avg_gain / avg_loss over *period* days.
    """
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()

    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))
    return df


BARS_PER_DAY = {
    "1m": 390, "2m": 195, "5m": 78, "15m": 26,
    "30m": 13, "60m": 7, "1h": 7, "90m": 5,
    "1d": 1, "1wk": 1, "1mo": 1,
}


def prepare_features(df: pd.DataFrame, interval: str = "1d") -> pd.DataFrame:
    """Run the full feature-engineering pipeline and drop incomplete rows.

    Window sizes are scaled by the number of bars per trading day for the
    given *interval* so that indicators cover equivalent calendar periods
    regardless of granularity.

    Returns a copy so the caller's original DataFrame is untouched.
    """
    bars = BARS_PER_DAY.get(interval, 1)
    short_window = max(7 * bars, 2)
    long_window = max(30 * bars, 2)
    rsi_window = max(14 * bars, 2)
    vol_window = max(bars, 2)

    df = df.copy()
    df["SMA_7"] = df["Close"].rolling(window=short_window).mean()
    df["SMA_30"] = df["Close"].rolling(window=long_window).mean()
    df = add_volatility(df, window=vol_window)
    df = add_rsi(df, period=rsi_window)
    df.dropna(inplace=True)
    print(f"[features] Engineered features. Shape after dropping NaNs: {df.shape}")
    return df

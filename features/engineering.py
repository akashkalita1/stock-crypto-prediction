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


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full feature-engineering pipeline and drop incomplete rows.

    Returns a copy so the caller's original DataFrame is untouched.
    """
    df = df.copy()
    df = add_rolling_averages(df)
    df = add_volatility(df)
    df = add_rsi(df)
    df.dropna(inplace=True)
    print(f"[features] Engineered features. Shape after dropping NaNs: {df.shape}")
    return df

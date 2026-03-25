"""Intraday feature engineering for the monitor models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from monitor.config import normalize_asset_type, normalize_interval


FEATURE_COLUMNS: list[str] = [
    "Close",
    "Volume",
    "SMA_5",
    "SMA_20",
    "Volatility_20",
    "RSI_14",
    "Return_1",
    "Return_3",
    "Return_6",
    "Volume_Z",
    "Intrabar_Range_Pct",
    "VWAP_Distance",
    "Session_Open_Distance",
    "Trend_Slope_5",
    "Breakout_20",
]


def monitor_feature_columns() -> list[str]:
    return list(FEATURE_COLUMNS)


def _session_index(df: pd.DataFrame, asset_type: str) -> pd.Index:
    index = pd.DatetimeIndex(df.index)
    if index.tz is not None:
        if normalize_asset_type(asset_type) == "stock":
            index = index.tz_convert("America/New_York")
        else:
            index = index.tz_convert("UTC")
    return index.normalize()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def _rolling_slope(values: np.ndarray) -> float:
    x = np.arange(len(values), dtype=float)
    if len(values) < 2 or np.allclose(values, values[0]):
        return 0.0
    slope, _ = np.polyfit(x, values.astype(float), 1)
    return float(slope)


def build_monitor_feature_frame(
    df: pd.DataFrame,
    *,
    interval: str,
    asset_type: str,
) -> pd.DataFrame:
    """Add intraday features and predictive targets to an OHLCV frame."""

    normalized_interval = normalize_interval(interval)
    normalized_asset = normalize_asset_type(asset_type)

    frame = df.copy()
    frame.index = pd.to_datetime(frame.index)
    if frame.index.tz is not None:
        frame.index = frame.index.tz_localize(None)

    frame["Return_1"] = frame["Close"].pct_change(1)
    frame["Return_3"] = frame["Close"].pct_change(3)
    frame["Return_6"] = frame["Close"].pct_change(6)
    frame["SMA_5"] = frame["Close"].rolling(5).mean()
    frame["SMA_20"] = frame["Close"].rolling(20).mean()

    log_returns = np.log(frame["Close"] / frame["Close"].shift(1))
    frame["Volatility_20"] = log_returns.rolling(20).std()
    frame["RSI_14"] = _rsi(frame["Close"], period=14)

    volume_mean = frame["Volume"].rolling(20).mean()
    volume_std = frame["Volume"].rolling(20).std().replace(0, np.nan)
    frame["Volume_Z"] = (frame["Volume"] - volume_mean) / volume_std

    frame["Intrabar_Range_Pct"] = (frame["High"] - frame["Low"]) / frame["Close"].replace(0, np.nan)

    session_key = _session_index(frame, normalized_asset)
    session_open = frame.groupby(session_key)["Close"].transform("first")
    frame["Session_Open_Distance"] = (frame["Close"] - session_open) / session_open.replace(0, np.nan)

    typical_price = (frame["High"] + frame["Low"] + frame["Close"]) / 3.0
    session_cum_pv = (typical_price * frame["Volume"]).groupby(session_key).cumsum()
    session_cum_volume = frame["Volume"].groupby(session_key).cumsum().replace(0, np.nan)
    frame["VWAP"] = session_cum_pv / session_cum_volume
    frame["VWAP_Distance"] = (frame["Close"] - frame["VWAP"]) / frame["VWAP"].replace(0, np.nan)

    frame["Trend_Slope_5"] = frame["Close"].rolling(5).apply(_rolling_slope, raw=True)

    recent_high = frame["High"].rolling(20).max().shift(1)
    recent_low = frame["Low"].rolling(20).min().shift(1)
    breakout_up = (frame["Close"] >= recent_high).astype(float)
    breakout_down = (frame["Close"] <= recent_low).astype(float) * -1.0
    frame["Breakout_20"] = breakout_up + breakout_down

    frame["Next_Close"] = frame["Close"].shift(-1)
    frame["Next_Return"] = frame["Next_Close"] / frame["Close"] - 1.0
    frame["Direction_Target"] = (frame["Next_Return"] > 0).astype(int)

    frame = frame.dropna().copy()
    frame["Interval"] = normalized_interval
    frame["Asset_Type"] = normalized_asset
    return frame

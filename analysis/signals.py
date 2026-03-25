"""
Trading-signal module.
Generates BUY / SELL / HOLD signals from technical indicators and LSTM
forecasts, then combines them via majority vote into a single composite
signal with a confidence score.
"""

from collections import Counter

import numpy as np
import pandas as pd


def _rsi_signal(rsi: float) -> tuple[str, str]:
    """Classify the latest RSI value into a directional signal."""
    if rsi < 30:
        return "BUY", f"RSI oversold ({rsi:.1f} < 30)"
    if rsi > 70:
        return "SELL", f"RSI overbought ({rsi:.1f} > 70)"
    return "HOLD", f"RSI neutral ({rsi:.1f})"


def _sma_crossover_signal(df: pd.DataFrame) -> tuple[str, str]:
    """Detect a golden / death cross on the last two rows of SMA_7 vs SMA_30."""
    prev_short = df["SMA_7"].iloc[-2]
    prev_long = df["SMA_30"].iloc[-2]
    curr_short = df["SMA_7"].iloc[-1]
    curr_long = df["SMA_30"].iloc[-1]

    if prev_short <= prev_long and curr_short > curr_long:
        return "BUY", "SMA golden cross (SMA_7 crossed above SMA_30)"
    if prev_short >= prev_long and curr_short < curr_long:
        return "SELL", "SMA death cross (SMA_7 crossed below SMA_30)"
    return "HOLD", "No SMA crossover detected"


def _lstm_trend_signal(
    current_close: float,
    forecast_prices: np.ndarray | None,
) -> tuple[str, str]:
    """Compare the mean LSTM forecast to the current close price."""
    if forecast_prices is None:
        return "HOLD", "No LSTM forecast provided"

    pct_change = (np.mean(forecast_prices) - current_close) / current_close

    if pct_change > 0.02:
        return "BUY", f"LSTM forecast +{pct_change:.1%} above current price"
    if pct_change < -0.02:
        return "SELL", f"LSTM forecast {pct_change:.1%} below current price"
    return "HOLD", f"LSTM forecast within ±2% ({pct_change:+.1%})"


def compute_signals(
    df: pd.DataFrame,
    forecast_prices: np.ndarray | None = None,
) -> dict:
    """Produce a composite trading signal from RSI, SMA crossover, and LSTM
    forecast sub-signals.

    Parameters
    ----------
    df : DataFrame
        Must contain columns ``Close``, ``SMA_7``, ``SMA_30``, ``RSI``
        with at least two rows (needed for crossover detection).
    forecast_prices : ndarray or None
        Array of predicted future prices from the LSTM model.

    Returns
    -------
    dict with keys ``signal``, ``confidence``, ``reasons``.
    """
    rsi_sig, rsi_reason = _rsi_signal(df["RSI"].iloc[-1])
    sma_sig, sma_reason = _sma_crossover_signal(df)
    lstm_sig, lstm_reason = _lstm_trend_signal(
        df["Close"].iloc[-1], forecast_prices
    )

    votes = [rsi_sig, sma_sig, lstm_sig]
    reasons = [rsi_reason, sma_reason, lstm_reason]

    counts = Counter(votes)
    winner, winner_count = counts.most_common(1)[0]

    # Three-way tie: every signal differs -> default to HOLD
    if winner_count == 1:
        winner = "HOLD"

    confidence = round(votes.count(winner) / len(votes), 2)

    return {
        "signal": winner,
        "confidence": confidence,
        "reasons": reasons,
    }


# ── smoke test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # --- Test 1: three-way tie (RSI=BUY, SMA=SELL, LSTM=HOLD) ----------------
    # RSI < 30 -> BUY
    # SMA_7 crosses below SMA_30 -> SELL
    # Forecast within ±2% of close -> HOLD
    tie_df = pd.DataFrame(
        {
            "Close": [100.0, 100.0],
            "SMA_7": [105.0, 95.0],   # was above SMA_30, now below -> SELL
            "SMA_30": [100.0, 100.0],
            "RSI": [25.0, 25.0],       # < 30 -> BUY
        }
    )
    tie_forecast = np.array([100.5, 101.0, 99.5])  # mean ≈ 100.3, ~+0.3% -> HOLD

    result_tie = compute_signals(tie_df, forecast_prices=tie_forecast)
    print("=== Test 1: Three-way tie ===")
    print(f"  Signal:     {result_tie['signal']}")
    print(f"  Confidence: {result_tie['confidence']}")
    for r in result_tie["reasons"]:
        print(f"  • {r}")
    assert result_tie["signal"] == "HOLD", f"Expected HOLD, got {result_tie['signal']}"
    assert result_tie["confidence"] == 0.33, f"Expected 0.33, got {result_tie['confidence']}"
    print("  ✓ tie-break correctly defaults to HOLD @ 0.33\n")

    # --- Test 2: majority BUY (RSI=BUY, SMA=HOLD, LSTM=BUY) ------------------
    majority_df = pd.DataFrame(
        {
            "Close": [100.0, 100.0],
            "SMA_7": [99.0, 99.0],     # no crossover -> HOLD
            "SMA_30": [100.0, 100.0],
            "RSI": [25.0, 25.0],        # < 30 -> BUY
        }
    )
    majority_forecast = np.array([105.0, 106.0])  # mean = 105.5, +5.5% -> BUY

    result_maj = compute_signals(majority_df, forecast_prices=majority_forecast)
    print("=== Test 2: Majority BUY ===")
    print(f"  Signal:     {result_maj['signal']}")
    print(f"  Confidence: {result_maj['confidence']}")
    for r in result_maj["reasons"]:
        print(f"  • {r}")
    assert result_maj["signal"] == "BUY", f"Expected BUY, got {result_maj['signal']}"
    assert result_maj["confidence"] == 0.67, f"Expected 0.67, got {result_maj['confidence']}"
    print("  ✓ majority vote correctly picks BUY @ 0.67\n")

    print("All signal smoke tests passed.")

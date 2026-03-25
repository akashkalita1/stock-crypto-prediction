"""
Visualization module.
Generates publication-quality Matplotlib charts for backtesting results
and feature exploration.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def plot_predictions(
    dates: np.ndarray,
    y_true: np.ndarray,
    lstm_preds: np.ndarray,
    lr_preds: np.ndarray,
    ticker: str,
) -> None:
    """Plot actual vs predicted prices for both models.

    Saves the figure to output/predictions.png and displays it.
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(dates, y_true, label="Actual", color="#1f77b4", linewidth=1.5)
    ax.plot(dates, lstm_preds, label="LSTM", color="#ff7f0e", linewidth=1.2, alpha=0.85)
    ax.plot(dates, lr_preds, label="Linear Regression", color="#2ca02c", linewidth=1.2, alpha=0.85)

    ax.set_title(f"{ticker} — Predicted vs Actual Close Price (Test Set)", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()

    plt.tight_layout()
    fig.savefig("output/predictions.png", dpi=150)
    print("[viz] Saved output/predictions.png")
    plt.show()


def plot_feature_overview(df: pd.DataFrame, ticker: str) -> None:
    """Generate a 3-panel chart of the engineered features.

    Panel 1: Close price with SMA_7 and SMA_30 overlaid.
    Panel 2: Daily volatility.
    Panel 3: RSI with overbought (70) and oversold (30) threshold lines.

    Saves the figure to output/features.png and displays it.
    """
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # ── Panel 1: Price + Moving Averages ────────────────────────────────────
    ax1 = axes[0]
    ax1.plot(df.index, df["Close"], label="Close", color="#1f77b4", linewidth=1.2)
    ax1.plot(df.index, df["SMA_7"], label="SMA 7", color="#ff7f0e", linewidth=1.0, alpha=0.8)
    ax1.plot(df.index, df["SMA_30"], label="SMA 30", color="#2ca02c", linewidth=1.0, alpha=0.8)
    ax1.set_ylabel("Price (USD)")
    ax1.set_title(f"{ticker} — Feature Overview", fontsize=14)
    ax1.legend(loc="best")
    ax1.grid(True, alpha=0.3)

    # ── Panel 2: Volatility ─────────────────────────────────────────────────
    ax2 = axes[1]
    ax2.plot(df.index, df["Volatility"], color="#d62728", linewidth=1.0)
    ax2.set_ylabel("Volatility")
    ax2.set_title("Daily Volatility (7-day rolling std of log returns)")
    ax2.grid(True, alpha=0.3)

    # ── Panel 3: RSI ────────────────────────────────────────────────────────
    ax3 = axes[2]
    ax3.plot(df.index, df["RSI"], color="#9467bd", linewidth=1.0)
    ax3.axhline(70, color="red", linestyle="--", linewidth=0.8, label="Overbought (70)")
    ax3.axhline(30, color="green", linestyle="--", linewidth=0.8, label="Oversold (30)")
    ax3.set_ylabel("RSI")
    ax3.set_xlabel("Date")
    ax3.set_title("Relative Strength Index (14-period)")
    ax3.set_ylim(0, 100)
    ax3.legend(loc="best")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig("output/features.png", dpi=150)
    print("[viz] Saved output/features.png")
    plt.show()

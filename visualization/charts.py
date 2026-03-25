"""
Visualization module.
Generates publication-quality Matplotlib charts for backtesting results
and feature exploration.
"""

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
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


# ── Forecast / Signals / Comparison Charts ───────────────────────────────────


def plot_forecast(
    df: pd.DataFrame,
    forecast_dict: dict,
    ticker: str,
    output_dir: str,
) -> None:
    """Plot historical Close price with a forward-looking forecast band.

    Parameters
    ----------
    df : DataFrame
        Historical OHLCV data with a DatetimeIndex and a ``Close`` column.
    forecast_dict : dict
        Output of :func:`models.lstm_model.forecast` — keys ``mean``,
        ``lower``, ``upper``, ``forecast_dates``.
    ticker : str
        Ticker symbol used for the chart title and filename.
    output_dir : str
        Directory where the PNG is saved.
    """
    mean = forecast_dict["mean"]
    lower = forecast_dict["lower"]
    upper = forecast_dict["upper"]
    forecast_dates = pd.to_datetime(forecast_dict["forecast_dates"])
    n = len(mean)

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(df.index, df["Close"], label="Historical Close", color="#1f77b4", linewidth=1.4)
    ax.plot(forecast_dates, mean, label="Forecast Mean", color="#ff7f0e",
            linewidth=1.4, linestyle="--")
    ax.fill_between(forecast_dates, lower, upper, color="orange", alpha=0.3,
                    label="90 % Confidence Band")

    history_start = df.index[max(len(df) - 180, 0)]
    ax.set_xlim(
        history_start,
        pd.to_datetime(forecast_dict["forecast_dates"][-1]) + pd.Timedelta(days=5),
    )

    ax.set_title(f"{ticker} — Price Forecast ({n} days)", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()

    plt.tight_layout()
    path = os.path.join(output_dir, f"forecast_{ticker}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[viz] Saved {path}")


def plot_signals(
    df: pd.DataFrame,
    signals_dict: dict,
    ticker: str,
    output_dir: str,
) -> None:
    """Plot Close price with a BUY/SELL marker and a signal summary text box.

    Parameters
    ----------
    df : DataFrame
        Historical OHLCV data with a DatetimeIndex and a ``Close`` column.
    signals_dict : dict
        Output of :func:`analysis.signals.compute_signals` — keys ``signal``,
        ``confidence``, ``reasons``.
    ticker : str
        Ticker symbol used for the chart title and filename.
    output_dir : str
        Directory where the PNG is saved.
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(df.index, df["Close"], label="Close", color="#1f77b4", linewidth=1.4)

    last_date = df.index[-1]
    last_price = df["Close"].iloc[-1]
    signal = signals_dict["signal"]

    if signal == "BUY":
        ax.scatter(last_date, last_price, marker="^", color="green", s=160,
                   zorder=5, label="BUY signal")
    elif signal == "SELL":
        ax.scatter(last_date, last_price, marker="v", color="red", s=160,
                   zorder=5, label="SELL signal")

    reasons_text = "\n".join(f"• {r}" for r in signals_dict["reasons"])
    box_text = (
        f"Signal: {signal}\n"
        f"Confidence: {signals_dict['confidence']:.0%}\n"
        f"{reasons_text}"
    )
    ax.text(
        0.02, 0.98, box_text,
        transform=ax.transAxes, fontsize=9, verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="wheat", alpha=0.8),
    )

    ax.set_title(f"{ticker} — Trading Signal", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()

    plt.tight_layout()
    path = os.path.join(output_dir, f"signals_{ticker}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[viz] Saved {path}")


def plot_accuracy(
    accuracy_log: pd.DataFrame,
    accuracy_summary: dict,
    ticker: str,
    output_dir: str,
) -> None:
    """Two-panel accuracy chart: price overlay and daily percentage error.

    Panel 1: Actual vs LSTM predicted close prices.
    Panel 2: Daily percentage error bars with +/-1 % and +/-5 % bands.

    Parameters
    ----------
    accuracy_log : pd.DataFrame
        Output of :func:`analysis.accuracy_tracker.build_accuracy_log`.
    accuracy_summary : dict
        Output of :func:`analysis.accuracy_tracker.compute_accuracy_summary`.
    ticker : str
        Ticker symbol used in chart title and filename.
    output_dir : str
        Directory where the PNG is saved.
    """
    dates = pd.to_datetime(accuracy_log["date"])
    actual = accuracy_log["actual"].values
    predicted = accuracy_log["predicted"].values
    pct_error = accuracy_log["pct_error"].values

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    # Panel 1 — Actual vs Predicted
    ax1 = axes[0]
    ax1.plot(dates, actual, label="Actual", color="#1f77b4", linewidth=1.4)
    ax1.plot(dates, predicted, label="LSTM Predicted", color="#ff7f0e",
             linewidth=1.2, alpha=0.85)
    ax1.set_ylabel("Price (USD)")
    ax1.set_title(
        f"{ticker} — Accuracy Overview  "
        f"(Dir: {accuracy_summary['direction_accuracy']:.1f}%  |  "
        f"Mean Err: {accuracy_summary['mean_pct_error']:.2f}%)",
        fontsize=13,
    )
    ax1.legend(loc="best")
    ax1.grid(True, alpha=0.3)

    # Panel 2 — Daily % Error with threshold bands
    ax2 = axes[1]
    bar_colors = ["#2ca02c" if e <= 1.0 else "#ff7f0e" if e <= 5.0 else "#d62728"
                  for e in pct_error]
    ax2.bar(dates, pct_error, color=bar_colors, width=1.0, alpha=0.8)
    ax2.axhline(1.0, color="green", linestyle="--", linewidth=0.8, label="1 % threshold")
    ax2.axhline(5.0, color="red", linestyle="--", linewidth=0.8, label="5 % threshold")
    ax2.set_ylabel("Absolute % Error")
    ax2.set_xlabel("Date")
    ax2.set_title("Daily Prediction Error", fontsize=13)
    ax2.legend(loc="best")
    ax2.grid(True, axis="y", alpha=0.3)

    fig.autofmt_xdate()
    plt.tight_layout()
    path = os.path.join(output_dir, f"accuracy_{ticker}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[viz] Saved {path}")


def plot_comparison(comparison_results: list[dict], output_dir: str) -> None:
    """Three-panel bar chart comparing tickers by Sharpe, drawdown, and return.

    Parameters
    ----------
    comparison_results : list[dict]
        One dict per ticker with keys ``ticker``, ``sharpe``,
        ``max_drawdown``, ``forecast_return_pct``.
    output_dir : str
        Directory where the PNG is saved.
    """
    tickers = [r["ticker"] for r in comparison_results]
    sharpes = [r["sharpe"] for r in comparison_results]
    drawdowns = [r["max_drawdown"] for r in comparison_results]
    returns = [r["forecast_return_pct"] for r in comparison_results]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Panel 1 — Sharpe Ratio
    axes[0].bar(tickers, sharpes, color="#1f77b4")
    axes[0].set_title("Sharpe Ratio", fontsize=13)
    axes[0].set_ylabel("Sharpe")
    axes[0].grid(True, axis="y", alpha=0.3)

    # Panel 2 — Max Drawdown (already negative)
    axes[1].bar(tickers, drawdowns, color="#d62728")
    axes[1].set_title("Max Drawdown", fontsize=13)
    axes[1].set_ylabel("Drawdown")
    axes[1].grid(True, axis="y", alpha=0.3)

    # Panel 3 — Forecasted Return %  (green if >= 0, red if < 0)
    bar_colors = ["#2ca02c" if r >= 0 else "#d62728" for r in returns]
    axes[2].bar(tickers, returns, color=bar_colors)
    axes[2].set_title("Forecasted Return %", fontsize=13)
    axes[2].set_ylabel("Return (%)")
    axes[2].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[viz] Saved {path}")

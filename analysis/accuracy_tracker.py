"""
Accuracy tracking utilities.
Builds a per-day accuracy log comparing LSTM predictions against actual
prices, computes summary statistics, and persists both to disk.
"""

import json
import os

import numpy as np
import pandas as pd


def build_accuracy_log(
    dates,
    y_actual: np.ndarray,
    lstm_preds: np.ndarray,
    ticker: str,
) -> pd.DataFrame:
    """Create a row-per-day accuracy log for the test set.

    Parameters
    ----------
    dates : DatetimeIndex or array-like
        One date per test sample.
    y_actual : np.ndarray
        Actual close prices (original scale).
    lstm_preds : np.ndarray
        LSTM-predicted close prices (original scale).
    ticker : str
        Ticker symbol stored in the log for traceability.

    Returns
    -------
    pd.DataFrame
        Columns: ``date``, ``ticker``, ``actual``, ``predicted``,
        ``abs_error``, ``pct_error``, ``direction_actual``,
        ``direction_pred``, ``direction_correct``, ``within_1pct``,
        ``within_5pct``.  The first row has NaN for the three
        direction columns (no prior price to compare against).
    """
    actual = np.asarray(y_actual, dtype=float)
    predicted = np.asarray(lstm_preds, dtype=float)

    abs_error = np.abs(actual - predicted)
    pct_error = abs_error / np.where(actual == 0, 1.0, np.abs(actual)) * 100

    # Direction: compare both actual and predicted prices against the last
    # known actual close. Row 0 has no predecessor so its direction fields
    # are NaN.
    direction_actual = np.empty(len(actual))
    direction_pred = np.empty(len(actual))
    direction_correct = np.empty(len(actual))

    direction_actual[0] = np.nan
    direction_pred[0] = np.nan
    direction_correct[0] = np.nan

    if len(actual) > 1:
        direction_actual[1:] = np.sign(actual[1:] - actual[:-1])
        direction_pred[1:] = np.sign(predicted[1:] - actual[:-1])
        direction_correct[1:] = (direction_actual[1:] == direction_pred[1:]).astype(float)

    log = pd.DataFrame({
        "date": dates,
        "ticker": ticker,
        "actual": actual,
        "predicted": predicted,
        "abs_error": abs_error,
        "pct_error": pct_error,
        "direction_actual": direction_actual,
        "direction_pred": direction_pred,
        "direction_correct": direction_correct,
        "within_1pct": pct_error <= 1.0,
        "within_5pct": pct_error <= 5.0,
    })
    return log


def compute_accuracy_summary(log: pd.DataFrame) -> dict:
    """Derive aggregate accuracy metrics from an accuracy log.

    Direction accuracy is computed only on rows where
    ``direction_correct`` is not NaN (i.e. all rows except the first).

    Returns
    -------
    dict
        Keys: ``direction_accuracy``, ``within_1pct_rate``,
        ``within_5pct_rate``, ``mean_pct_error``, ``best_day``,
        ``worst_day``.
    """
    valid_dir = log["direction_correct"].dropna()
    direction_accuracy = float(valid_dir.mean() * 100) if len(valid_dir) > 0 else 0.0

    within_1pct_rate = float(log["within_1pct"].mean() * 100)
    within_5pct_rate = float(log["within_5pct"].mean() * 100)
    mean_pct_error = float(log["pct_error"].mean())

    best_idx = log["pct_error"].idxmin()
    worst_idx = log["pct_error"].idxmax()
    best_day = str(log.loc[best_idx, "date"])[:10]
    worst_day = str(log.loc[worst_idx, "date"])[:10]

    return {
        "direction_accuracy": direction_accuracy,
        "within_1pct_rate": within_1pct_rate,
        "within_5pct_rate": within_5pct_rate,
        "mean_pct_error": mean_pct_error,
        "best_day": best_day,
        "worst_day": worst_day,
    }


def save_accuracy_log(
    log: pd.DataFrame,
    summary: dict,
    ticker: str,
    output_dir: str,
) -> None:
    """Persist the accuracy log CSV and summary JSON to *output_dir*.

    Files created:
        ``accuracy_log_{ticker}.csv``
        ``accuracy_summary_{ticker}.json``
    """
    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, f"accuracy_log_{ticker}.csv")
    log.to_csv(csv_path, index=False)
    print(f"[accuracy] Saved {csv_path}")

    json_path = os.path.join(output_dir, f"accuracy_summary_{ticker}.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[accuracy] Saved {json_path}")

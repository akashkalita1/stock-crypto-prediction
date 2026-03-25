"""
Evaluation module.
Computes regression metrics and prints a formatted comparison table.
"""

import numpy as np


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate MAE and RMSE between true and predicted values.

    Returns:
        {"mae": float, "rmse": float}
    """
    errors = y_true - y_pred
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    return {"mae": mae, "rmse": rmse}


def print_comparison(lstm_metrics: dict, lr_metrics: dict) -> None:
    """Print a side-by-side comparison of LSTM vs Linear Regression metrics."""
    header = f"{'Metric':<10} {'LSTM':>14} {'Lin. Reg.':>14}"
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for key in ("mae", "rmse"):
        label = key.upper()
        lstm_val = lstm_metrics[key]
        lr_val = lr_metrics[key]
        print(f"{label:<10} {lstm_val:>14.4f} {lr_val:>14.4f}")
    print(sep + "\n")

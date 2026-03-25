"""
Evaluation module.
Computes regression metrics, prints a formatted comparison table, and
persists run metadata enriched with forecast / signal / risk data.
"""

import json
import os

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


def save_metadata(
    base_metadata: dict,
    output_dir: str,
    forecast_dict: dict | None = None,
    signals_dict: dict | None = None,
    risk_dict: dict | None = None,
    accuracy_dict: dict | None = None,
) -> None:
    """Persist run metadata as JSON, optionally enriched with analysis results.

    Parameters
    ----------
    base_metadata : dict
        Core run info produced by :func:`hardware.build_run_metadata`.
    output_dir : str
        Directory in which ``run_metadata.json`` is written.
    forecast_dict : dict or None
        Output of :func:`models.lstm_model.forecast`.  When provided the
        metadata gains a ``forecast`` section with short- and long-horizon
        summaries.
    signals_dict : dict or None
        Output of :func:`analysis.signals.compute_signals`.
    risk_dict : dict or None
        Output of :func:`analysis.risk.compute_risk_metrics`.
    accuracy_dict : dict or None
        Output of :func:`analysis.accuracy_tracker.compute_accuracy_summary`.
    """
    metadata = dict(base_metadata)

    if forecast_dict is not None:
        mean = forecast_dict["mean"]
        lower = forecast_dict["lower"]
        upper = forecast_dict["upper"]
        n = len(mean)

        one_d_mean = float(mean[0]) if n > 0 else None
        seven_d_mean = float(np.mean(mean[:min(7, n)])) if n > 0 else None

        thirty_d_mean = float(np.mean(mean[:min(30, n)])) if n > 0 else None
        ci_idx = min(29, n - 1) if n > 0 else 0
        ci = (
            {"lower": float(lower[ci_idx]), "upper": float(upper[ci_idx])}
            if n > 0
            else None
        )

        metadata["forecast"] = {
            "days": n,
            "mean": mean,
            "lower": lower,
            "upper": upper,
            "forecast_dates": forecast_dict.get("forecast_dates", []),
            "short_horizon": {
                "1d_mean": one_d_mean,
                "7d_mean": seven_d_mean,
            },
            "long_horizon": {
                "30d_mean": thirty_d_mean,
                "confidence_interval": ci,
            },
        }

    if signals_dict is not None:
        metadata["signal"] = signals_dict

    if risk_dict is not None:
        metadata["risk"] = risk_dict

    if accuracy_dict is not None:
        metadata["accuracy"] = accuracy_dict

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "run_metadata.json")
    with open(path, "w") as f:
        json.dump(
            metadata, f, indent=2,
            default=lambda x: float(x) if hasattr(x, "__float__") else str(x),
        )
    print(f"[meta] Saved run metadata to {path}")

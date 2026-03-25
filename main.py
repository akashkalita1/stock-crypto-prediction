#!/usr/bin/env python3
"""
Stock & Crypto Price Predictor
==============================
CLI application that fetches historical OHLCV data, engineers technical
features, trains an LSTM and a Linear Regression model, evaluates both,
and generates visual backtesting charts.

Usage:
    python main.py --ticker BTC-USD --start 2020-01-01 --end 2025-01-01
    python main.py --ticker AAPL --mode fast
"""

import argparse
import json
import os
from datetime import datetime, timedelta

import config
from hardware import seed_everything, build_run_metadata
from data.ingestion import fetch_ohlcv
from features.engineering import prepare_features
from models.lstm_model import create_sequences, train_lstm, predict_lstm
from models.baseline import train_linear_regression, predict_linear_regression
from evaluation.metrics import compute_metrics, print_comparison
from visualization.charts import plot_predictions, plot_feature_overview


def parse_args() -> argparse.Namespace:
    default_end = datetime.today().strftime("%Y-%m-%d")
    default_start = (datetime.today() - timedelta(days=5 * 365)).strftime("%Y-%m-%d")

    parser = argparse.ArgumentParser(
        description="Stock & Crypto Price Predictor — LSTM vs Linear Regression"
    )
    parser.add_argument(
        "--ticker",
        type=str,
        required=True,
        help='Yahoo Finance ticker symbol (e.g. AAPL, BTC-USD, ETH-USD)',
    )
    parser.add_argument(
        "--start",
        type=str,
        default=default_start,
        help=f"Start date YYYY-MM-DD (default: {default_start})",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=default_end,
        help=f"End date YYYY-MM-DD (default: {default_end})",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["safe", "fast"],
        default=None,
        help="Device mode: 'safe' (CPU for LSTM, reproducible) or 'fast' (MPS for all)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs("output", exist_ok=True)

    # Override config.DEVICE_MODE if --mode was passed on the CLI
    if args.mode is not None:
        config.DEVICE_MODE = args.mode

    seed_everything()

    # ── 1. Data Ingestion ───────────────────────────────────────────────────
    raw_df = fetch_ohlcv(args.ticker, args.start, args.end)

    # ── 2. Feature Engineering ──────────────────────────────────────────────
    df = prepare_features(raw_df)

    # ── 3. Feature Overview Chart ───────────────────────────────────────────
    plot_feature_overview(df, args.ticker)

    # ── 4. Prepare arrays for modelling ─────────────────────────────────────
    feature_data = df[config.FEATURE_COLUMNS].values
    target_data = df[config.TARGET_COLUMN].values

    X, y = create_sequences(feature_data, target_data, config.SEQUENCE_LENGTH)

    split_idx = int(len(X) * config.TRAIN_SPLIT)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    print(
        f"\n[split] Train: {X_train.shape[0]} samples | "
        f"Test: {X_test.shape[0]} samples  "
        f"(sequence length = {config.SEQUENCE_LENGTH})\n"
    )

    # ── 5. Train & Predict — LSTM ───────────────────────────────────────────
    lstm_model, lstm_feat_scaler, lstm_tgt_scaler, device_choice = train_lstm(
        X_train, y_train
    )
    lstm_preds = predict_lstm(
        lstm_model, X_test, lstm_feat_scaler, lstm_tgt_scaler, device_choice.device
    )

    # ── 6. Train & Predict — Linear Regression ─────────────────────────────
    lr_model, lr_feat_scaler, lr_tgt_scaler = train_linear_regression(X_train, y_train)
    lr_preds = predict_linear_regression(lr_model, X_test, lr_feat_scaler, lr_tgt_scaler)

    # ── 7. Evaluate ─────────────────────────────────────────────────────────
    lstm_metrics = compute_metrics(y_test, lstm_preds)
    lr_metrics = compute_metrics(y_test, lr_preds)
    print_comparison(lstm_metrics, lr_metrics)

    # ── 8. Predictions Chart ────────────────────────────────────────────────
    offset = split_idx + config.SEQUENCE_LENGTH
    test_dates = df.index[offset : offset + len(y_test)]
    plot_predictions(test_dates, y_test, lstm_preds, lr_preds, args.ticker)

    # ── 9. Save Run Metadata ────────────────────────────────────────────────
    metadata = build_run_metadata(
        ticker=args.ticker,
        start=args.start,
        end=args.end,
        device_choice=device_choice,
        lstm_metrics=lstm_metrics,
        lr_metrics=lr_metrics,
    )
    meta_path = "output/run_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"[meta] Saved run metadata to {meta_path}")


if __name__ == "__main__":
    main()

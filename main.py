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
    python main.py --tickers AAPL,MSFT,BTC-USD --forecast-days 30
    python main.py --ticker AAPL --invest-report --dashboard
"""

import argparse
import json
import os
import traceback
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import config
from hardware import seed_everything, build_run_metadata
from data.ingestion import fetch_ohlcv, _safe_end_date
from features.engineering import prepare_features
from models.lstm_model import (
    create_sequences,
    train_lstm,
    predict_lstm,
    forecast,
    get_last_window,
)
from models.baseline import train_linear_regression, predict_linear_regression
from evaluation.metrics import compute_metrics, print_comparison, save_metadata
from visualization.charts import (
    plot_predictions,
    plot_feature_overview,
    plot_forecast,
    plot_signals,
    plot_comparison,
    plot_accuracy,
)
from analysis.accuracy_tracker import (
    build_accuracy_log,
    compute_accuracy_summary,
    save_accuracy_log,
)
from analysis.accuracy_report import generate_accuracy_report
from analysis.signals import compute_signals
from analysis.risk import compute_risk_metrics
from analysis.comparison import run_comparison

MONITOR_INTERVALS = {"5m", "15m", "1h"}


def parse_args() -> argparse.Namespace:
    default_end = _safe_end_date(pd.Timestamp.today().strftime("%Y-%m-%d"))
    default_start = (datetime.today() - timedelta(days=5 * 365)).strftime("%Y-%m-%d")

    parser = argparse.ArgumentParser(
        description="Stock & Crypto Price Predictor — LSTM vs Linear Regression"
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default=None,
        help="Yahoo Finance ticker symbol (e.g. AAPL, BTC-USD, ETH-USD)",
    )
    parser.add_argument(
        "--tickers",
        type=str,
        default=None,
        help='Comma-separated tickers for comparison mode (e.g. "AAPL,BTC-USD,ETH-USD")',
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
    parser.add_argument(
        "--forecast-days",
        type=int,
        default=30,
        help="Number of business days to forecast ahead (default: 30)",
    )
    parser.add_argument(
        "--interval",
        type=str,
        default="1d",
        choices=["1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h",
                 "1d", "1wk", "1mo"],
        help="Data granularity. Intraday intervals have yfinance history limits.",
    )
    parser.add_argument(
        "--invest-report",
        action="store_true",
        help="Run signal and risk analysis and include them in the JSON output",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch the Flask dashboard after the pipeline completes (port 5050)",
    )
    parser.add_argument(
        "--monitor",
        action="store_true",
        help="Run the live intraday advisory monitor instead of the batch pipeline",
    )
    parser.add_argument(
        "--watchlist",
        type=str,
        default=None,
        help='Comma-separated tickers for monitor mode (e.g. "AAPL,BTC-USD")',
    )
    parser.add_argument(
        "--monitor-config",
        type=str,
        default=None,
        help="Optional JSON file used to seed the monitor watchlist/settings",
    )
    parser.add_argument(
        "--retrain-now",
        action="store_true",
        help="Force an immediate retrain for the current monitor watchlist before continuing",
    )

    args = parser.parse_args()

    if args.monitor and args.tickers:
        parser.error("--tickers comparison mode cannot be combined with --monitor.")

    if not args.monitor and not args.tickers and not args.ticker:
        parser.error("Either --ticker or --tickers is required.")

    return args


def _json_default(x):
    """Fallback serializer for objects json cannot handle natively (e.g. numpy scalars)."""
    if hasattr(x, "__float__"):
        return float(x)
    return str(x)


def _monitor_interval_from_args(args: argparse.Namespace) -> str:
    interval = args.interval
    if interval == "1d":
        return "15m"
    if interval not in MONITOR_INTERVALS:
        raise SystemExit(
            f"[error] Unsupported monitor interval '{interval}'. "
            f"Use one of: {', '.join(sorted(MONITOR_INTERVALS))}."
        )
    return interval


def _load_monitor_seed_config(path: str):
    from monitor import MonitorWatchlistConfig

    with open(path) as handle:
        payload = json.load(handle)
    return MonitorWatchlistConfig.from_dict(payload)


def _build_monitor_items(args: argparse.Namespace):
    from monitor import WatchlistItem, normalize_asset_type

    tickers: list[str] = []
    if args.watchlist:
        tickers.extend(part.strip().upper() for part in args.watchlist.split(",") if part.strip())
    if args.ticker:
        tickers.append(args.ticker.strip().upper())

    interval = _monitor_interval_from_args(args)
    items = []
    seen: set[str] = set()
    for ticker in tickers:
        if ticker in seen:
            continue
        seen.add(ticker)
        items.append(
            WatchlistItem(
                ticker=ticker,
                asset_type=normalize_asset_type(None, ticker),
                interval=interval,
                enabled=True,
            ).normalized()
        )
    return items


def run_monitor_mode(args: argparse.Namespace) -> None:
    from monitor import MonitorService, MonitorSettings

    settings = MonitorSettings(output_dir="output")
    service = MonitorService(settings=settings)

    if args.monitor_config:
        seeded_config = _load_monitor_seed_config(args.monitor_config)
        service.worker.save_watchlist(seeded_config)

    cli_items = _build_monitor_items(args)
    if cli_items:
        service.set_watchlist(cli_items)

    watchlist = service.get_watchlist()
    forced_tickers = [item.ticker for item in watchlist.items] if args.retrain_now else None

    if forced_tickers or watchlist.items:
        service.run_once(force_tickers=forced_tickers)

    if args.dashboard:
        process = service.start_process()
        try:
            from dashboard.app import app

            print("\n[monitor] Starting advisory worker and Flask dashboard on http://localhost:5050 ...")
            app.run(debug=False, port=5050)
        finally:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        return

    print("[monitor] Starting advisory worker in foreground mode.")
    service.run_forever()


def main() -> None:
    args = parse_args()
    os.makedirs("output", exist_ok=True)
    pipeline_succeeded = False

    if args.mode is not None:
        config.DEVICE_MODE = args.mode

    seed_everything()

    if args.monitor:
        run_monitor_mode(args)
        return

    try:
        INTRADAY_INTERVALS = {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"}
        if args.interval in INTRADAY_INTERVALS:
            print(f"[intraday] Interval  : {args.interval}")
            print(f"[intraday] Note      : yfinance limits history for this interval.")
            print(f"[intraday] Forecasts : clock-time bars, not business days.")

        # ════════════════════════════════════════════════════════════════════
        # Comparison mode — multiple tickers
        # ════════════════════════════════════════════════════════════════════
        if args.tickers:
            ticker_list = [t.strip() for t in args.tickers.split(",")]
            results = run_comparison(
                ticker_list, args.start, args.end, args.forecast_days, config,
                interval=args.interval,
            )

            with open("output/comparison_results.json", "w") as f:
                json.dump(results, f, indent=2, default=_json_default)
            print("[meta] Saved output/comparison_results.json")

            if results:
                plot_comparison(results, "output")

        # ════════════════════════════════════════════════════════════════════
        # Single-ticker mode
        # ════════════════════════════════════════════════════════════════════
        else:
            # ── 1. Data Ingestion ───────────────────────────────────────────
            raw_df = fetch_ohlcv(args.ticker, args.start, args.end, interval=args.interval)

            # ── 2. Feature Engineering ──────────────────────────────────────
            df = prepare_features(raw_df, interval=args.interval)

            # ── 3. Feature Overview Chart ───────────────────────────────────
            plot_feature_overview(df, args.ticker)

            # ── 4. Prepare arrays for modelling ─────────────────────────────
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

            # ── 5. Train & Predict — LSTM ───────────────────────────────────
            lstm_model, lstm_feat_scaler, lstm_tgt_scaler, device_choice = train_lstm(
                X_train, y_train
            )
            lstm_preds = predict_lstm(
                lstm_model, X_test, lstm_feat_scaler, lstm_tgt_scaler,
                device_choice.device,
            )

            # ── 6. Train & Predict — Linear Regression ─────────────────────
            lr_model, lr_feat_scaler, lr_tgt_scaler = train_linear_regression(
                X_train, y_train,
            )
            lr_preds = predict_linear_regression(
                lr_model, X_test, lr_feat_scaler, lr_tgt_scaler,
            )

            # ── 7. Evaluate ─────────────────────────────────────────────────
            lstm_metrics = compute_metrics(y_test, lstm_preds)
            lr_metrics = compute_metrics(y_test, lr_preds)
            print_comparison(lstm_metrics, lr_metrics)

            # ── 8. Predictions Chart ────────────────────────────────────────
            offset = split_idx + config.SEQUENCE_LENGTH
            test_dates = df.index[offset : offset + len(y_test)]
            plot_predictions(test_dates, y_test, lstm_preds, lr_preds, args.ticker)

            # ── 8b. Accuracy Tracking ──────────────────────────────────────
            accuracy_log = build_accuracy_log(
                test_dates, y_test, lstm_preds, args.ticker,
            )
            accuracy_summary = compute_accuracy_summary(accuracy_log)
            plot_accuracy(accuracy_log, accuracy_summary, args.ticker, "output")
            save_accuracy_log(accuracy_log, accuracy_summary, args.ticker, "output")
            generate_accuracy_report(
                log_path=f"output/accuracy_log_{args.ticker}.csv",
                summary=accuracy_summary,
                ticker=args.ticker,
                output_dir="output",
            )
            print(f"[accuracy] Report saved to output/accuracy_report_{args.ticker}.html")

            print()
            print("─" * 44)
            print(f"{'Accuracy Metric':<28} {'Value':>14}")
            print("─" * 44)
            print(f"{'Direction Accuracy':<28} {accuracy_summary['direction_accuracy']:>13.2f}%")
            print(f"{'Within 1%':<28} {accuracy_summary['within_1pct_rate']:>13.2f}%")
            print(f"{'Within 5%':<28} {accuracy_summary['within_5pct_rate']:>13.2f}%")
            print(f"{'Mean % Error':<28} {accuracy_summary['mean_pct_error']:>13.2f}%")
            print(f"{'Best Day':<28} {accuracy_summary['best_day']:>14}")
            print(f"{'Worst Day':<28} {accuracy_summary['worst_day']:>14}")
            print("─" * 44)
            print()

            # ── 9. Forecast ─────────────────────────────────────────────────
            last_window = get_last_window(X, lstm_feat_scaler)
            forecast_dict = forecast(
                lstm_model, last_window, args.forecast_days,
                lstm_feat_scaler, lstm_tgt_scaler, device_choice.device,
                interval=args.interval,
                last_timestamp=df.index[-1],
            )
            plot_forecast(df, forecast_dict, args.ticker, "output")

            # ── 10. Signals & Risk (opt-in) ─────────────────────────────────
            signals_dict = None
            risk_dict = None

            if args.invest_report:
                signals_dict = compute_signals(
                    df, forecast_prices=np.array(forecast_dict["mean"]),
                )
                risk_dict = compute_risk_metrics(
                    df,
                    interval=args.interval,
                    ticker=args.ticker,
                )
                plot_signals(df, signals_dict, args.ticker, "output")

            # ── 11. Save Run Metadata ───────────────────────────────────────
            base_metadata = build_run_metadata(
                ticker=args.ticker,
                start=args.start,
                end=args.end,
                device_choice=device_choice,
                lstm_metrics=lstm_metrics,
                lr_metrics=lr_metrics,
            )
            save_metadata(
                base_metadata, "output",
                forecast_dict=forecast_dict,
                signals_dict=signals_dict,
                risk_dict=risk_dict,
                accuracy_dict=accuracy_summary,
            )
        pipeline_succeeded = True

    except Exception as e:
        print(f"[error] Pipeline failed: {e}")
        traceback.print_exc()
        raise SystemExit(1) from e

    # ════════════════════════════════════════════════════════════════════════
    # Optional: launch dashboard
    # ════════════════════════════════════════════════════════════════════════
    if args.dashboard and pipeline_succeeded:
        from dashboard.app import app
        print("\n[dashboard] Starting Flask server on http://localhost:5050 ...")
        app.run(debug=False, port=5050)


if __name__ == "__main__":
    main()

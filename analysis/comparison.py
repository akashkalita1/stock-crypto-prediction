"""
Multi-ticker comparison pipeline.
Runs the full predict-and-analyse workflow for each ticker in a list,
collecting results into a unified structure for side-by-side evaluation.
"""

import traceback

import numpy as np

import config
from data.ingestion import fetch_ohlcv
from features.engineering import prepare_features
from models.lstm_model import create_sequences, train_lstm, predict_lstm, forecast, get_last_window
from models.baseline import train_linear_regression, predict_linear_regression
from evaluation.metrics import compute_metrics
from analysis.signals import compute_signals
from analysis.risk import compute_risk_metrics
from analysis.accuracy_tracker import build_accuracy_log, compute_accuracy_summary, save_accuracy_log
from analysis.accuracy_report import generate_accuracy_report


def run_comparison(
    tickers: list,
    start: str,
    end: str,
    forecast_days: int,
    cfg,
    interval: str = "1d",
) -> list:
    """Run the full pipeline for every ticker and return a list of result dicts.

    Each ticker is processed independently inside a try/except so a single
    failure does not abort the entire batch.

    Parameters
    ----------
    tickers : list[str]
        Yahoo Finance symbols (e.g. ``["AAPL", "BTC-USD"]``).
    start, end : str
        Date range in ``YYYY-MM-DD`` format.
    forecast_days : int
        Number of business days to forecast ahead.
    cfg : module
        The project ``config`` module (passed explicitly so callers
        don't need to import it separately).
    interval : str
        Bar size passed through to ``fetch_ohlcv``, ``prepare_features``,
        and ``forecast``.  Defaults to ``"1d"``.

    Returns
    -------
    list[dict]
        One dict per *successfully processed* ticker.  Each dict contains
        keys: ``ticker``, ``lstm_metrics``, ``lr_metrics``, ``forecast``,
        ``signals``, ``risk``, ``sharpe``, ``max_drawdown``,
        ``forecast_return_pct``.
    """
    results: list[dict] = []

    for ticker in tickers:
        print(f"\n{'='*60}")
        print(f"[compare] Processing {ticker} ...")
        print(f"{'='*60}")

        try:
            # 1. Ingest
            raw_df = fetch_ohlcv(ticker, start, end, interval=interval)

            # 2. Feature engineering
            df = prepare_features(raw_df, interval=interval)

            # 3. Sequence creation + train/test split
            feature_data = df[cfg.FEATURE_COLUMNS].values
            target_data = df[cfg.TARGET_COLUMN].values
            X, y = create_sequences(feature_data, target_data, cfg.SEQUENCE_LENGTH)

            split_idx = int(len(X) * cfg.TRAIN_SPLIT)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]

            # 4. Train LSTM
            lstm_model, lstm_feat_scaler, lstm_tgt_scaler, device_choice = train_lstm(
                X_train, y_train
            )

            # 4b. Train Linear Regression
            lr_model, lr_feat_scaler, lr_tgt_scaler = train_linear_regression(
                X_train, y_train
            )

            # 5. Predict on test set
            lstm_preds = predict_lstm(
                lstm_model, X_test, lstm_feat_scaler, lstm_tgt_scaler,
                device_choice.device,
            )
            lr_preds = predict_linear_regression(
                lr_model, X_test, lr_feat_scaler, lr_tgt_scaler,
            )

            # 6. Evaluation metrics
            lstm_metrics = compute_metrics(y_test, lstm_preds)
            lr_metrics = compute_metrics(y_test, lr_preds)

            # 6b. Accuracy tracking
            accuracy_summary = None
            try:
                accuracy_log = build_accuracy_log(
                    df.index[-len(y_test):], y_test, lstm_preds, ticker,
                )
                accuracy_summary = compute_accuracy_summary(accuracy_log)
                save_accuracy_log(accuracy_log, accuracy_summary, ticker, "output")
                generate_accuracy_report(
                    log_path=f"output/accuracy_log_{ticker}.csv",
                    summary=accuracy_summary,
                    ticker=ticker,
                    output_dir="output",
                )
            except Exception:
                print(f"[compare] {ticker} accuracy tracking failed — skipping.")
                traceback.print_exc()

            # 7. Forecast
            last_window = get_last_window(X, lstm_feat_scaler)
            forecast_dict = forecast(
                lstm_model, last_window, forecast_days,
                lstm_feat_scaler, lstm_tgt_scaler, device_choice.device,
                interval=interval,
                last_timestamp=df.index[-1],
            )

            # 8. Signals
            forecast_mean = np.array(forecast_dict["mean"])
            signals_dict = compute_signals(df, forecast_prices=forecast_mean)

            # 9. Risk metrics
            risk_dict = compute_risk_metrics(df, interval=interval, ticker=ticker)

            # 10. Build result
            current_close = float(df["Close"].iloc[-1])
            forecast_end = forecast_dict["mean"][-1]
            forecast_return_pct = (forecast_end - current_close) / current_close * 100

            result = {
                "ticker": ticker,
                "lstm_metrics": lstm_metrics,
                "lr_metrics": lr_metrics,
                "forecast": forecast_dict,
                "signals": signals_dict,
                "risk": risk_dict,
                "sharpe": risk_dict["sharpe"],
                "max_drawdown": risk_dict["max_drawdown"],
                "forecast_return_pct": round(float(forecast_return_pct), 4),
            }
            if accuracy_summary is not None:
                result["accuracy"] = accuracy_summary
            results.append(result)

            print(f"[compare] {ticker} completed successfully.")

        except Exception:
            print(f"[compare] {ticker} FAILED — skipping.")
            traceback.print_exc()
            continue

    print(f"\n[compare] Finished. {len(results)}/{len(tickers)} tickers succeeded.")
    return results

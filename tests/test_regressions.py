import os
import tempfile
import unittest
from argparse import Namespace
from unittest import mock

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

import main
from analysis.accuracy_tracker import build_accuracy_log
from analysis.risk import compute_risk_metrics
from data.ingestion import fetch_ohlcv
from models.lstm_model import forecast
from visualization.charts import plot_forecast


class ConstantModel(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], device=x.device)


class RegressionFixTests(unittest.TestCase):
    def test_accuracy_direction_uses_previous_actual_close(self):
        dates = pd.date_range("2025-01-01", periods=3, freq="D")
        actual = np.array([100.0, 90.0, 110.0])
        predicted = np.array([95.0, 96.0, 97.0])

        log = build_accuracy_log(dates, actual, predicted, "TEST")

        self.assertTrue(np.isnan(log.loc[0, "direction_pred"]))
        self.assertEqual(log.loc[1, "direction_pred"], -1.0)
        self.assertEqual(log.loc[2, "direction_pred"], 1.0)
        self.assertTrue(log.loc[1, "direction_correct"])
        self.assertTrue(log.loc[2, "direction_correct"])

    @mock.patch("data.ingestion.yf.download")
    def test_fetch_ohlcv_makes_end_date_inclusive(self, mock_download):
        mock_download.return_value = pd.DataFrame(
            {
                "Open": [1.0],
                "High": [1.0],
                "Low": [1.0],
                "Close": [1.0],
                "Volume": [1.0],
            },
            index=pd.to_datetime(["2025-03-07"]),
        )

        fetch_ohlcv("AAPL", "2025-03-03", "2025-03-07", interval="1d")

        self.assertEqual(mock_download.call_args.kwargs["end"], "2025-03-08")

    def test_forecast_dates_anchor_to_last_observed_timestamp(self):
        model = ConstantModel()
        device = torch.device("cpu")

        feature_scaler = MinMaxScaler().fit(np.linspace(90, 110, 200 * 5).reshape(200, 5))
        target_scaler = MinMaxScaler().fit(np.linspace(90, 110, 200).reshape(-1, 1))
        last_window_raw = np.linspace(95, 105, 60 * 5).reshape(60, 5)
        last_window = feature_scaler.transform(last_window_raw)

        result = forecast(
            model,
            last_window,
            3,
            feature_scaler,
            target_scaler,
            device,
            interval="1d",
            last_timestamp=pd.Timestamp("2025-01-31"),
        )

        self.assertEqual(result["forecast_dates"][0], "2025-02-03 00:00")

    def test_plot_forecast_handles_short_history(self):
        df = pd.DataFrame(
            {"Close": np.linspace(100, 120, 100)},
            index=pd.date_range("2025-01-01", periods=100, freq="D"),
        )
        forecast_dict = {
            "mean": [121.0, 122.0, 123.0],
            "lower": [119.0, 120.0, 121.0],
            "upper": [123.0, 124.0, 125.0],
            "forecast_dates": ["2025-04-11 00:00", "2025-04-12 00:00", "2025-04-13 00:00"],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            plot_forecast(df, forecast_dict, "TEST", tmpdir)
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "forecast_TEST.png")))

    def test_risk_metrics_use_interval_specific_annualization(self):
        prices = pd.DataFrame({"Close": [100.0, 102.0, 101.0, 103.0, 104.0]})
        period_returns = prices["Close"].pct_change().dropna()
        std_ret = period_returns.std()

        stock_metrics = compute_risk_metrics(prices, interval="1h", ticker="AAPL")
        crypto_metrics = compute_risk_metrics(prices, interval="1h", ticker="BTC-USD")

        self.assertEqual(stock_metrics["annualized_volatility"], round(float(std_ret * np.sqrt(7 * 252)), 4))
        self.assertEqual(crypto_metrics["annualized_volatility"], round(float(std_ret * np.sqrt(24 * 365)), 4))

    def test_main_exits_on_pipeline_failure_before_dashboard_launch(self):
        args = Namespace(
            ticker="AAPL",
            tickers=None,
            start="2025-01-01",
            end="2025-01-10",
            mode=None,
            forecast_days=30,
            interval="1d",
            invest_report=False,
            dashboard=True,
            monitor=False,
            watchlist=None,
            monitor_config=None,
            retrain_now=False,
        )

        with mock.patch("main.parse_args", return_value=args), \
             mock.patch("main.seed_everything"), \
             mock.patch("main.fetch_ohlcv", side_effect=RuntimeError("boom")), \
             mock.patch("traceback.print_exc"), \
             mock.patch("builtins.print") as mock_print:
            with self.assertRaises(SystemExit) as exc:
                main.main()

        self.assertEqual(exc.exception.code, 1)
        dashboard_messages = [
            call.args[0]
            for call in mock_print.call_args_list
            if call.args and isinstance(call.args[0], str)
        ]
        self.assertFalse(any("[dashboard] Starting" in message for message in dashboard_messages))


if __name__ == "__main__":
    unittest.main()

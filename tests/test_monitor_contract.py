import gzip
import json
import os
import unittest
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from monitor import (
    MonitorSettings,
    MonitorStorage,
    MonitorWatchlistConfig,
    NeutralSentimentProvider,
    TickerState,
    WatchlistItem,
)
from monitor.scoring import apply_anti_flap, score_intraday_bundle
from monitor.sentiment import StaticSentimentProvider
from monitor.worker import should_monitor_ticker


class FakeBundle:
    def __init__(self):
        self.ticker = "AAPL"
        self.asset_type = "stock"
        self.interval = "5m"
        self.trained_at = "2026-03-25T17:00:00Z"
        self.model_age_minutes = 12.0

    def predict_latest(self, frame):
        latest = frame.iloc[-1].to_dict()
        return {
            "ticker": self.ticker,
            "asset_type": self.asset_type,
            "interval": self.interval,
            "current_close": float(frame["Close"].iloc[-1]),
            "last_bar_time": frame.index[-1].isoformat(),
            "direction_prob_up": 0.84,
            "move_prediction": 0.013,
            "lstm_forecast_price": float(frame["Close"].iloc[-1] * 1.01),
            "lstm_forecast_dict": {
                "mean": [float(frame["Close"].iloc[-1] * 1.01)],
                "lower": [float(frame["Close"].iloc[-1] * 0.99)],
                "upper": [float(frame["Close"].iloc[-1] * 1.02)],
                "forecast_dates": [frame.index[-1].isoformat()],
            },
            "latest_row": latest,
        }


def _sample_frame():
    index = pd.date_range("2026-03-25 14:30:00", periods=80, freq="5min")
    base = np.arange(80, dtype=float)
    frame = pd.DataFrame(
        {
            "Close": 100 + base * 0.3,
            "Volume": 1000 + base * 5,
            "SMA_5": 99.5 + base * 0.3,
            "SMA_20": 98.0 + base * 0.25,
            "Volatility_20": 0.01,
            "RSI_14": 55 + (base % 10),
            "Return_1": 0.001,
            "Return_3": 0.002,
            "Return_6": 0.004,
            "Volume_Z": 1.2,
            "Intrabar_Range_Pct": 0.006,
            "VWAP_Distance": 0.004,
            "Session_Open_Distance": 0.009,
            "Trend_Slope_5": 0.18,
            "Breakout_20": 1.0,
            "High": 100.5 + base * 0.3,
            "Low": 99.5 + base * 0.3,
            "Open": 99.8 + base * 0.3,
        },
        index=index,
    )
    return frame


class MonitorContractTests(unittest.TestCase):
    def test_score_intraday_bundle_returns_expected_monitor_fields(self):
        bundle = FakeBundle()
        frame = _sample_frame()
        result = score_intraday_bundle(
            bundle,
            frame,
            sentiment_provider=StaticSentimentProvider(score=0.25, status="configured"),
            current_time=frame.index[-1].to_pydatetime(),
        )

        self.assertIn(result.stance, {"BULLISH", "BEARISH", "NEUTRAL"})
        self.assertIn(result.action, {"BUY", "SELL", "HOLD"})
        self.assertGreaterEqual(result.confidence, 0.0)
        self.assertLessEqual(result.confidence, 1.0)
        self.assertEqual(result.interval, "5m")
        self.assertIsInstance(result.reasons, list)
        self.assertIsNotNone(result.model_age_minutes)
        self.assertEqual(result.sentiment_status, "configured")

    def test_anti_flapping_holds_first_confirmation_and_promotes_on_second(self):
        first_action, first_pending, first_count = apply_anti_flap(None, "BUY")
        previous = TickerState(
            ticker="AAPL",
            asset_type="stock",
            interval="5m",
            action="HOLD",
            pending_action=first_pending,
            pending_count=first_count,
        )
        second_action, second_pending, second_count = apply_anti_flap(previous, "BUY")

        self.assertEqual(first_action, "HOLD")
        self.assertEqual(first_pending, "BUY")
        self.assertEqual(first_count, 1)
        self.assertEqual(second_action, "BUY")
        self.assertIsNone(second_pending)
        self.assertEqual(second_count, 0)

    def test_market_hours_gating_respects_asset_type(self):
        stock_open = pd.Timestamp("2026-03-25 10:00:00", tz="America/New_York")
        stock_closed = pd.Timestamp("2026-03-28 10:00:00", tz="America/New_York")
        crypto_time = pd.Timestamp("2026-03-28 03:00:00", tz="America/Los_Angeles")

        self.assertTrue(should_monitor_ticker(asset_type="stock", timestamp=stock_open))
        self.assertFalse(should_monitor_ticker(asset_type="stock", timestamp=stock_closed))
        self.assertTrue(should_monitor_ticker(asset_type="crypto", timestamp=crypto_time))

    def test_sentiment_fallback_is_neutral_when_provider_is_missing(self):
        snapshot = NeutralSentimentProvider().fetch("AAPL", interval="5m", asset_type="stock")
        self.assertEqual(snapshot.score, 0.0)
        self.assertEqual(snapshot.status, "news unavailable")


class MonitorPersistenceTests(unittest.TestCase):
    def test_history_gzip_roundtrip_rotation_and_command_queue(self):
        with TemporaryDirectory() as tmpdir:
            storage = MonitorStorage(MonitorSettings(output_dir=tmpdir))
            config = MonitorWatchlistConfig(
                items=[WatchlistItem(ticker="AAPL", asset_type="stock", interval="5m")]
            )
            storage.save_watchlist_config(config)

            state = storage.load_state()
            state.tickers["AAPL"] = TickerState(
                ticker="AAPL",
                asset_type="stock",
                interval="5m",
                action="BUY",
                stance="BULLISH",
                confidence=0.81,
            )
            storage.save_state(state)

            storage.append_history_record(
                {
                    "timestamp": "2026-03-31T23:55:00Z",
                    "ticker": "AAPL",
                    "event_type": "signal_change",
                    "message": "HOLD -> BUY",
                }
            )
            storage.append_history_record(
                {
                    "timestamp": "2026-04-01T00:05:00Z",
                    "ticker": "AAPL",
                    "event_type": "update",
                    "message": "Tick completed",
                }
            )
            storage.request_retrain("AAPL")
            requests, refresh_requested = storage.consume_retrain_requests()

            self.assertEqual(requests, ["AAPL"])
            self.assertFalse(refresh_requested)
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "monitor_history.jsonl.gz")))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "monitor_history_2026-03.jsonl.gz")))

            records = storage.read_history()
            self.assertEqual(len(records), 2)
            self.assertEqual(records[-1]["ticker"], "AAPL")

            with gzip.open(os.path.join(tmpdir, "monitor_history.jsonl.gz"), "rt", encoding="utf-8") as handle:
                lines = [json.loads(line) for line in handle if line.strip()]
            self.assertEqual(len(lines), 1)
            self.assertEqual(lines[0]["event_type"], "update")

    def test_dashboard_compatible_state_snapshot_can_be_loaded(self):
        with TemporaryDirectory() as tmpdir:
            storage = MonitorStorage(MonitorSettings(output_dir=tmpdir))
            config = storage.save_watchlist_config(
                MonitorWatchlistConfig(
                    items=[WatchlistItem(ticker="AAPL", asset_type="stock", interval="5m")]
                )
            )
            state = storage.load_state()
            state.watchlist_version = config.version
            state.tickers["AAPL"] = TickerState(
                ticker="AAPL",
                asset_type="stock",
                interval="5m",
                action="BUY",
                stance="BULLISH",
                confidence=0.84,
                reasons=["ensemble score 0.84"],
                last_update_time="2026-03-25T17:15:00Z",
            )
            storage.save_state(state)

            payload = storage.state_snapshot(storage.load_state())
            self.assertIn("tickers", payload)
            self.assertIn("AAPL", payload["tickers"])
            self.assertEqual(payload["tickers"]["AAPL"]["action"], "BUY")


if __name__ == "__main__":
    unittest.main()

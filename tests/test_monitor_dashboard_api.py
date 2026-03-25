import gzip
import json
import os
import unittest
from tempfile import TemporaryDirectory
from unittest import mock

import dashboard.app as dashboard_app


class DashboardMonitorApiTests(unittest.TestCase):
    def _write_monitor_files(self, tmpdir: str):
        with open(os.path.join(tmpdir, "monitor_config.json"), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "version": 2,
                    "updated_at": "2026-03-25T17:10:00Z",
                    "sentiment_enabled": True,
                    "items": [
                        {"ticker": "AAPL", "asset_type": "stock", "interval": "5m", "enabled": True},
                        {"ticker": "BTC-USD", "asset_type": "crypto", "interval": "15m", "enabled": True},
                    ],
                },
                handle,
                indent=2,
            )

        with open(os.path.join(tmpdir, "monitor_state.json"), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "generated_at": "2026-03-25T17:15:00Z",
                    "watchlist_version": 2,
                    "tickers": {
                        "AAPL": {
                            "ticker": "AAPL",
                            "asset_type": "stock",
                            "interval": "5m",
                            "stance": "BULLISH",
                            "action": "BUY",
                            "confidence": 0.81,
                            "freshness_seconds": 12,
                            "model_age_minutes": 9,
                            "last_update_time": "2026-03-25T17:15:00Z",
                            "sentiment_status": "configured",
                            "reasons": ["ensemble score 0.81"],
                            "status": "ok",
                        }
                    },
                    "events": [
                        {
                            "timestamp": "2026-03-25T17:15:00Z",
                            "ticker": "AAPL",
                            "event_type": "signal_change",
                            "message": "HOLD -> BUY",
                            "level": "info",
                        }
                    ],
                },
                handle,
                indent=2,
            )

        with gzip.open(os.path.join(tmpdir, "monitor_history.jsonl.gz"), "wt", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "timestamp": "2026-03-25T17:15:00Z",
                        "ticker": "AAPL",
                        "event_type": "signal_change",
                        "message": "HOLD -> BUY",
                    }
                )
                + "\n"
            )

    def test_state_endpoint_reads_latest_monitor_snapshot(self):
        with TemporaryDirectory() as tmpdir:
            self._write_monitor_files(tmpdir)
            with mock.patch.object(dashboard_app, "OUTPUT_DIR", tmpdir):
                client = dashboard_app.app.test_client()
                response = client.get("/api/monitor/state")

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertIn("watchlist", payload)
        self.assertIn("summary", payload)
        self.assertEqual(payload["watchlist"][0]["ticker"], "AAPL")
        self.assertEqual(payload["watchlist"][0]["action"], "BUY")
        self.assertEqual(payload["summary"]["watchlist_total"], 2)

    def test_history_endpoint_supports_limit_and_offset(self):
        with TemporaryDirectory() as tmpdir:
            self._write_monitor_files(tmpdir)
            with mock.patch.object(dashboard_app, "OUTPUT_DIR", tmpdir):
                client = dashboard_app.app.test_client()
                response = client.get("/api/monitor/history?limit=1&offset=0")

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["page_size"], 1)
        self.assertEqual(len(payload["items"]), 1)
        self.assertEqual(payload["items"][0]["ticker"], "AAPL")

    def test_watchlist_update_and_retrain_queue_use_worker_file_formats(self):
        with TemporaryDirectory() as tmpdir:
            self._write_monitor_files(tmpdir)
            with mock.patch.object(dashboard_app, "OUTPUT_DIR", tmpdir):
                client = dashboard_app.app.test_client()
                watchlist_response = client.post(
                    "/api/monitor/watchlist",
                    json={"ticker": "MSFT", "asset_type": "stock", "interval": "1h", "enabled": True},
                )
                retrain_response = client.post("/api/monitor/retrain", json={"ticker": "MSFT"})

                with open(os.path.join(tmpdir, "monitor_config.json"), encoding="utf-8") as handle:
                    config = json.load(handle)
                with open(os.path.join(tmpdir, "monitor_commands.jsonl"), encoding="utf-8") as handle:
                    commands = [json.loads(line) for line in handle if line.strip()]

        self.assertEqual(watchlist_response.status_code, 200)
        self.assertEqual(retrain_response.status_code, 200)
        self.assertEqual(config["items"][-1]["ticker"], "MSFT")
        self.assertEqual(commands[-1]["type"], "retrain")
        self.assertEqual(commands[-1]["tickers"], ["MSFT"])


if __name__ == "__main__":
    unittest.main()

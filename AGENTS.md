# AGENTS.md

## Project Scope

This repository has two primary runtime workflows:

- Batch forecasting pipeline for a single ticker or a comparison set.
- Live intraday advisory monitor that persists state into `output/` and can be viewed through the Flask dashboard.

The main entrypoint for both workflows is `main.py`.

## Environment

- Preferred interpreter: `venv/bin/python`
- Supported Python version in docs: `3.10+`
- Install dependencies with:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

If the shell is not activated, use `venv/bin/python` explicitly. In this workspace, `python -m unittest ...` failed until the virtualenv interpreter was used.

There is currently no repo-local `Makefile`, `pyproject.toml`, `tox`, `nox`, `ruff`, `black`, or `pytest` configuration. Do not invent those workflows. The verified test runner is `unittest`.

## Verified Commands

### Batch Pipeline

Single-ticker daily run:

```bash
venv/bin/python main.py --ticker AAPL --start 2020-01-01 --end 2025-01-01 --forecast-days 30 --invest-report
```

Single-ticker run plus dashboard:

```bash
venv/bin/python main.py --ticker BTC-USD --start 2022-01-01 --end 2025-01-01 --forecast-days 30 --invest-report --dashboard
```

Intraday batch run:

```bash
venv/bin/python main.py --ticker AAPL --interval 5m --start 2025-01-24 --end 2025-03-25 --forecast-days 78
```

Comparison mode:

```bash
venv/bin/python main.py --tickers AAPL,BTC-USD,ETH-USD,SPY --start 2023-01-01 --end 2025-01-01 --forecast-days 30
```

### Live Monitor

Monitor mode is separate from comparison mode. `--tickers` cannot be combined with `--monitor`.

Use `--watchlist` for a comma-separated live watchlist, or pass a single `--ticker`. Supported monitor intervals are `5m`, `15m`, and `1h`. If monitor mode is started with the default `--interval 1d`, the code maps that to `15m`.

Start the monitor in foreground mode:

```bash
venv/bin/python main.py --monitor --watchlist AAPL,BTC-USD --interval 5m
```

Start the monitor and dashboard together on `http://localhost:5050`:

```bash
venv/bin/python main.py --monitor --watchlist AAPL,BTC-USD --interval 15m --dashboard
```

Seed the monitor from a JSON config file and force an immediate retrain:

```bash
venv/bin/python main.py --monitor --monitor-config monitor.seed.json --retrain-now --dashboard
```

Minimal seed config shape:

```json
{
  "sentiment_enabled": true,
  "items": [
    { "ticker": "AAPL", "asset_type": "stock", "interval": "5m", "enabled": true },
    { "ticker": "BTC-USD", "asset_type": "crypto", "interval": "15m", "enabled": true }
  ]
}
```

### Dashboard and Monitor API

`--dashboard` launches the Flask app on port `5050`. The dashboard reads batch artifacts when present and can also operate with monitor files only.

Useful API commands once the dashboard is running:

```bash
curl http://localhost:5050/api/monitor/state
```

```bash
curl "http://localhost:5050/api/monitor/history?limit=25&offset=0"
```

```bash
curl -X POST http://localhost:5050/api/monitor/watchlist \
  -H "Content-Type: application/json" \
  -d '{"ticker":"MSFT","asset_type":"stock","interval":"1h","enabled":true}'
```

```bash
curl -X POST http://localhost:5050/api/monitor/retrain \
  -H "Content-Type: application/json" \
  -d '{"ticker":"MSFT"}'
```

```bash
curl -X PATCH http://localhost:5050/api/monitor/settings \
  -H "Content-Type: application/json" \
  -d '{"poll_interval_seconds":30,"sentiment_enabled":true}'
```

The dashboard and worker coordinate through files in `output/`:

- `output/monitor_config.json`
- `output/monitor_state.json`
- `output/monitor_history.jsonl.gz`
- `output/monitor_history_YYYY-MM.jsonl.gz`
- `output/monitor_commands.jsonl`
- `output/monitor_models/`
- `output/run_metadata.json`
- `output/comparison_results.json`

## Test Commands

Run the full suite:

```bash
venv/bin/python -m unittest discover -s tests -v
```

Run the monitor contract and persistence tests:

```bash
venv/bin/python -m unittest discover -s tests -p 'test_monitor_contract.py' -v
```

Run the dashboard monitor API tests:

```bash
venv/bin/python -m unittest discover -s tests -p 'test_monitor_dashboard_api.py' -v
```

Run the regression tests for batch pipeline behavior:

```bash
venv/bin/python -m unittest discover -s tests -p 'test_regressions.py' -v
```

When changing `monitor/` or dashboard monitor APIs, run the monitor contract and dashboard API test groups. When changing forecasting, ingestion, charts, or risk logic, run the regression tests at minimum.

## Working Notes

- Batch runs write charts, metadata, comparison results, and accuracy reports into `output/`.
- The dashboard reads directly from `output/`; it does not require a separate database or service.
- The monitor worker consumes queued actions from `output/monitor_commands.jsonl` and clears them after processing.

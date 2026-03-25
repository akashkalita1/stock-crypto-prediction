# Release Notes

## v0.2.0 — Investment Intelligence Update (2026-03-25)

### New Features
- **Forward Forecasting** — N-day ahead price prediction using
  autoregressive LSTM rollout with Monte Carlo Dropout confidence
  intervals (`--forecast-days`, default 30)
- **Investment Signals** — Composite BUY/SELL/HOLD signal derived
  from RSI, SMA crossover, and LSTM trend vote (`--invest-report`)
- **Risk Metrics** — Sharpe ratio, max drawdown, annualized
  volatility, win rate computed from historical returns
- **Accuracy Tracker** — Per-day log of direction accuracy,
  within-1%/5% error bands, best/worst prediction days
- **Multi-ticker Comparison** — Run the full pipeline across
  multiple tickers and compare Sharpe, drawdown, forecast return
  side by side (`--tickers`)
- **Web Dashboard** — Dark-themed Flask dashboard at
  localhost:5050 showing all charts, metrics, and a live
  Chart.js forecast visualization (`--dashboard`)
- **Intraday Support** — 1m, 5m, 15m, 30m, 1h data via `--interval`
  with automatic yfinance history limit enforcement and
  interval-aware feature engineering windows
- **Interactive HTML Accuracy Report** — Self-contained HTML report
  with Chart.js visualizations and sortable log table
  (`output/accuracy_report_{ticker}.html`)
- **Accuracy Report Dashboard Route** — Accuracy reports accessible
  via the Flask dashboard at `/accuracy/<ticker>`

### Bug Fixes & Improvements
- Interval-aware SMA/RSI/Volatility windows (no longer hardcoded)
- Timezone normalization for intraday DataFrame indices
- NumPy-safe JSON serialization for all output files
- Graceful metadata fallbacks in dashboard template
- Forecast dates use business-day calendar (daily) or
  clock-time bars (intraday)
- Accuracy tracker wired into single-ticker and comparison
  pipeline (was missing from main.py)
- Dashboard date range auto-adjusts for off-hours and weekends
- Dashboard launches with existing output files even if the
  pipeline errors

### Breaking Changes
- None — all v0.1.0 CLI commands work identically

### Upgrade
```bash
git pull
pip install -r requirements.txt
```

---

## v0.1.0 — Initial Release (2026-03-25)
- LSTM + Linear Regression backtesting pipeline
- Yahoo Finance data, SMA/RSI/Volatility features
- MAE/RMSE evaluation, prediction charts, run metadata JSON
- Apple Silicon MPS support, reproducible seeding

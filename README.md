<div align="center">

# 📈 Stock & Crypto Price Predictor

### **Batch Forecasting Pipeline + Live Intraday Advisory Monitor**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![pandas](https://img.shields.io/badge/pandas-2.2+-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![Flask](https://img.shields.io/badge/Flask-3.0+-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![Release](https://img.shields.io/github/v/release/akashkalita1/stock-crypto-prediction?style=for-the-badge)](https://github.com/akashkalita1/stock-crypto-prediction/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

<br>

A modular Python application for **batch price forecasting** and **live intraday advisory monitoring** across stocks and crypto. The repo combines a **2-layer LSTM** (PyTorch), linear and tabular scikit-learn models, technical indicators, confidence-banded forecasts, buy/sell/hold signals, multi-ticker comparison, and a live Flask dashboard with watchlist polling.

**Built with hardware-aware defaults for Apple Silicon — reproducible by default.**

<br>

[Getting Started](#-getting-started) · [Usage](#-usage) · [How It Works](#-how-it-works) · [Screenshots](#-screenshots) · [Configuration](#%EF%B8%8F-configuration)

---

</div>

## ✨ Features

| | Feature | Details |
|---|---|---|
| 📊 | **Data Source** | Yahoo Finance — stocks, crypto, ETFs, any valid ticker |
| 🕐 | **Intraday Support** | 1m, 5m, 15m, 30m, 1h intervals via `--interval` flag |
| 🧮 | **Technical Indicators** | SMA_7, SMA_30, daily volatility, RSI (interval-aware windows) |
| 🧠 | **Deep Learning Model** | 2-layer LSTM with dropout (PyTorch) |
| 📏 | **Baseline Model** | Linear Regression on flattened windows (scikit-learn) |
| ⚡ | **Live Monitor Mode** | Local single-user watchlist polling with `5m` / `15m` / `1h` intervals |
| 🤖 | **Hybrid Advisory Scoring** | LSTM + direction model + regime/move score + optional sentiment hook |
| 🔮 | **Future Forecasting** | N-day ahead forecast with Monte Carlo Dropout confidence intervals |
| 🎯 | **Accuracy Tracker** | Direction accuracy, within-1%/5% rates, best/worst day log |
| 📢 | **Investment Signals** | RSI + SMA crossover + LSTM trend → composite BUY/SELL/HOLD |
| 📉 | **Risk Metrics** | Sharpe ratio, max drawdown, annualized volatility, win rate |
| 🔀 | **Multi-ticker Compare** | Side-by-side Sharpe, drawdown, and forecast return comparison |
| 🌐 | **Web Dashboard** | Live-first Flask dashboard on localhost:5050 with watchlist, history, and batch artifacts |
| 🍎 | **Hardware Aware** | Auto-detects CUDA / MPS / CPU — Apple Silicon optimized |
| 🔒 | **Reproducible** | Seeded Python, NumPy, PyTorch — deterministic by default |
| 💾 | **State Persistence** | Batch run metadata plus live monitor state, config, history, and retrain queue files |

---

## 📸 Screenshots

### Prediction Backtesting
![Predictions](docs/images/predictions.png)

### Forward Forecast with Confidence Interval
![Forecast](docs/images/forecast.png)

### Investment Signals Overlay
![Signals](docs/images/signals.png)

### Accuracy Tracker
![Accuracy](docs/images/accuracy.png)

### Multi-Ticker Comparison
![Comparison](docs/images/comparison.png)

<!-- TODO: manual screenshot — launch with --dashboard, open localhost:5050, save to docs/images/dashboard.png -->
### Web Dashboard
![Dashboard](docs/images/dashboard.png)

### Feature Engineering Overview
![Features](docs/images/features.png)

---

## 🏗️ Project Structure

```
stock-crypto-prediction/
├── main.py                      # CLI entry point
├── config.py                    # Hyperparameters and constants
├── hardware.py                  # Device detection and seeding
├── data/
│   └── ingestion.py             # OHLCV fetch with interval + tz handling
├── features/
│   └── engineering.py           # Interval-aware SMA, volatility, RSI
├── models/
│   ├── lstm_model.py            # LSTM + forecast() + MC Dropout
│   └── baseline.py              # Linear Regression baseline
├── monitor/
│   ├── service.py               # Monitor process/service facade
│   ├── worker.py                # Background watchlist polling worker
│   ├── modeling.py              # Intraday bundle training + persistence
│   ├── scoring.py               # Hybrid advisory scoring + anti-flap logic
│   ├── storage.py               # Monitor state/config/history persistence
│   └── ...                      # Features, config, sentiment, shared types
├── analysis/
│   ├── signals.py               # BUY/SELL/HOLD composite signal
│   ├── risk.py                  # Sharpe, drawdown, volatility, win rate
│   ├── accuracy_tracker.py      # Prediction accuracy logging
│   ├── accuracy_report.py       # Interactive HTML accuracy report
│   └── comparison.py            # Multi-ticker pipeline runner
├── evaluation/
│   └── metrics.py               # MAE/RMSE + save_metadata()
├── visualization/
│   └── charts.py                # All Matplotlib chart functions
├── dashboard/
│   ├── app.py                   # Flask backend
│   └── templates/
│       └── index.html           # Dark-themed single-page UI
├── output/                      # Generated charts + JSON (gitignored)
├── docs/images/                 # README screenshots
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- **pip** (comes with Python)
- Works on **macOS** (Apple Silicon optimized), **Linux**, and **Windows**

### Installation

```bash
# 1  Clone the repository
git clone https://github.com/akashkalita1/stock-crypto-prediction.git
cd stock-crypto-prediction

# 2  Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# 3  Install dependencies
pip install -r requirements.txt
```

> **Tip:** On Apple Silicon Macs, PyTorch automatically detects the MPS backend. No extra setup needed.
>
> **Important:** use the repo virtualenv for all commands. The system `python` may not have the required modules. Examples below assume either `source venv/bin/activate` or explicit use of `./venv/bin/python`.

---

## 💻 Usage

This repo now has **two modes**:

1. **Batch forecasting mode** for one-off runs, backtests, forecasts, and comparison reports
2. **Monitor mode** for live intraday advisory polling with the dashboard

### Batch Forecasting Mode

```bash
./venv/bin/python main.py --ticker <SYMBOL> [options]
```

| Argument | Required | Default | Description |
|---|---|---|---|
| `--ticker` | Single mode only | — | Yahoo Finance ticker (`AAPL`, `BTC-USD`) |
| `--tickers` | Comparison mode | — | Comma-separated tickers (`AAPL,BTC-USD,ETH-USD`) |
| `--start` | No | 5 years ago | Start date `YYYY-MM-DD` |
| `--end` | No | Today | End date `YYYY-MM-DD` |
| `--interval` | No | `1d` | Granularity: `1m` `5m` `15m` `30m` `1h` `1d` `1wk` `1mo` |
| `--forecast-days` | No | `30` | Days ahead to forecast |
| `--invest-report` | No | `False` | Run signals + risk metrics |
| `--dashboard` | No | `False` | Launch Flask dashboard on port 5050 |
| `--mode` | No | `safe` | `safe` = CPU / `fast` = MPS GPU |

### Monitor Mode

```bash
./venv/bin/python main.py --monitor [monitor options]
```

| Argument | Required | Default | Description |
|---|---|---|---|
| `--monitor` | Yes | `False` | Switch from batch forecasting into live monitor mode |
| `--watchlist` | No | existing config | Comma-separated tickers to seed the monitor watchlist |
| `--monitor-config` | No | `output/monitor_config.json` | Optional JSON file used to seed monitor settings/watchlist |
| `--retrain-now` | No | `False` | Force immediate retraining for the current monitor watchlist before continuing |
| `--interval` | No | `15m` in monitor mode | Curated monitor intervals: `5m`, `15m`, `1h` |
| `--dashboard` | No | `False` | Launch the live dashboard alongside the monitor worker |

### Examples

```bash
# Daily prediction with forecast and investment report
./venv/bin/python main.py --ticker AAPL --start 2020-01-01 --end 2025-01-01 \
  --forecast-days 30 --invest-report

# Launch the web dashboard after the run
./venv/bin/python main.py --ticker BTC-USD --start 2022-01-01 --end 2025-01-01 \
  --forecast-days 30 --invest-report --dashboard

# Intraday 5-minute data (last 60 days max)
./venv/bin/python main.py --ticker AAPL --interval 5m \
  --start 2025-01-24 --end 2025-03-25 --forecast-days 78

# Multi-ticker comparison
./venv/bin/python main.py --tickers AAPL,BTC-USD,ETH-USD,SPY \
  --start 2023-01-01 --end 2025-01-01 --forecast-days 30

# Crypto — 1-hour intraday (last 730 days max)
./venv/bin/python main.py --ticker ETH-USD --interval 1h \
  --start 2023-03-25 --end 2025-03-25 --forecast-days 24

# Live advisory monitor with a seeded watchlist and dashboard
./venv/bin/python main.py --monitor --watchlist AAPL,BTC-USD --dashboard

# Force an immediate retrain for the current monitor watchlist
./venv/bin/python main.py --monitor --retrain-now
```

---

## 🔬 How It Works

### Batch Forecasting Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                        PIPELINE OVERVIEW                            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ① Seed  ──► ② Fetch OHLCV ──► ③ Feature Engineering              │
│                (interval-aware)    (SMA, Vol, RSI)                  │
│                     │                    │                          │
│  ④ Feature Chart ◄──┘                   │                          │
│                                          ▼                          │
│  ⑤ Sequence Windowing (60-bar lookback)                             │
│                                          │                          │
│  ⑥ Chronological Train/Test Split (80/20)                          │
│          │                                                          │
│   ┌──────┴──────┐                                                  │
│   ▼             ▼                                                   │
│  LSTM        Linear Reg                                             │
│   │             │                                                   │
│   └──────┬──────┘                                                   │
│          ▼                                                           │
│  ⑦ Evaluate (MAE / RMSE)                                           │
│  ⑧ Accuracy Tracker (direction, 1%/5% bands)                       │
│  ⑨ Forecast (MC Dropout → mean/lower/upper)                        │
│  ⑩ Signals (RSI + SMA crossover + LSTM trend → composite)         │
│  ⑪ Risk Metrics (Sharpe, drawdown, volatility, win rate)           │
│  ⑫ Save Metadata JSON + all charts                                 │
│  ⑬ Dashboard (optional Flask launch)                               │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Step-by-step

| Step | What Happens |
|:---:|---|
| **1** | **Seed everything** — pins Python, NumPy, and PyTorch random generators |
| **2** | **Data ingestion** — downloads OHLCV data for the specified ticker, date range, and interval |
| **3** | **Feature engineering** — computes interval-aware SMA-7, SMA-30, daily volatility, and RSI; drops incomplete rows |
| **4** | **Feature overview chart** — saves a 3-panel chart (price + SMAs, volatility, RSI) |
| **5** | **Sequence windowing** — creates 60-bar lookback windows for both models |
| **6** | **Chronological split** — 80% train / 20% test, no shuffling (prevents data leakage) |
| **7** | **Model training** — trains the LSTM (50 epochs) and fits Linear Regression on the same data |
| **8** | **Evaluation** — prints a side-by-side MAE and RMSE comparison table |
| **9** | **Accuracy tracker** — logs direction accuracy, within-1%/5% rates, best/worst day |
| **10** | **Forecast** — autoregressive N-day rollout with Monte Carlo Dropout confidence intervals |
| **11** | **Investment signals** — RSI + SMA crossover + LSTM trend vote → composite BUY/SELL/HOLD |
| **12** | **Risk metrics** — Sharpe ratio, max drawdown, annualized volatility, win rate |
| **13** | **Save metadata** — writes `output/run_metadata.json` with full run details |

### Live Intraday Monitor

The monitor mode runs as a **local background worker** with file-based
state persistence that the Flask dashboard reads live.

1. Load or seed the watchlist from `output/monitor_config.json`
2. Poll enabled tickers on curated `5m` / `15m` / `1h` cadences
3. Fetch fresh OHLCV history and engineer intraday monitor features
4. Train or load a per-ticker intraday bundle:
   LSTM + direction model + move/regime model
5. Score each ticker into advisory `BULLISH` / `BEARISH` / `NEUTRAL`
   and `BUY` / `SELL` / `HOLD`
6. Apply anti-flap logic so a new non-hold signal needs confirmation
7. Persist:
   `monitor_state.json`, `monitor_config.json`, `monitor_history*.jsonl.gz`,
   `monitor_commands.jsonl`, and serialized model bundles
8. The dashboard polls those artifacts every 15 seconds and exposes:
   live watchlist state, recent events, history, config updates, and manual retrain actions

---

## 📋 Sample Terminal Output

```
[hardware] Device : cpu
[hardware] Reason : Safe mode — CPU forced for LSTM (MPS recurrent ops are numerically unstable)
[hardware] Mode   : safe
[data] Downloading BTC-USD from 2020-01-01 to 2025-01-01 ...
[data] Received 1827 rows for BTC-USD.
[features] Engineered features. Shape after dropping NaNs: (1797, 10)
[viz] Saved output/features.png

[split] Train: 1389 samples | Test: 348 samples  (sequence length = 60)

[lstm] Training for 50 epochs (batch_size=64) ...
       Epoch   1/50  Loss: 0.004532
       Epoch  10/50  Loss: 0.001247
       Epoch  20/50  Loss: 0.000891
       Epoch  30/50  Loss: 0.000743
       Epoch  40/50  Loss: 0.000654
       Epoch  50/50  Loss: 0.000589
[lr] Linear Regression fitted.

────────────────────────────────────────
Metric               LSTM      Lin. Reg.
────────────────────────────────────────
MAE            2109.4321      2401.8832
RMSE           2743.1120      3055.7691
────────────────────────────────────────

[forecast] 30-day forecast complete. Mean final price: $103,412.88
[signals] Composite signal: BUY  (RSI=42.1, SMA crossover=+, LSTM trend=UP)
[risk] Sharpe: 1.84 | Max Drawdown: -23.4% | Win Rate: 54.2%
[viz] Saved output/predictions.png
[viz] Saved output/forecast.png
[viz] Saved output/signals.png
[viz] Saved output/accuracy.png
[meta] Saved run metadata to output/run_metadata.json
```

---

## 🖥️ Hardware & Device Modes

This project is optimized for **Apple Silicon Macs** (M1/M2/M3/M4) but runs on **any platform**.

### Safe Mode *(default)*

| | |
|---|---|
| **LSTM device** | CPU — MPS has known numerical instability with recurrent ops in PyTorch |
| **Random seeds** | All pinned (Python, NumPy, PyTorch) |
| **Deterministic** | `torch.use_deterministic_algorithms` enabled |
| **DataLoader** | Seeded generator, zero workers for maximum reproducibility |
| **Best for** | Portfolio demos, interviews, and CI |

### Fast Mode

| | |
|---|---|
| **LSTM device** | MPS (Apple Silicon GPU) when available |
| **Random seeds** | Still pinned, but MPS non-determinism means results may vary |
| **Best for** | Rapid experimentation and hyperparameter sweeps |

```
# Device info printed at every run start:
[hardware] Device : cpu
[hardware] Reason : Safe mode — CPU forced for LSTM (MPS recurrent ops are numerically unstable)
[hardware] Mode   : safe
```

---

## ⚙️ Configuration

All hyperparameters are centralized in **`config.py`** — tune everything in one place:

| Parameter | Default | Description |
|:---|:---:|---|
| `SEED` | `42` | Global random seed for reproducibility |
| `DEVICE_MODE` | `"safe"` | `"safe"` (CPU for LSTM) or `"fast"` (MPS for all) |
| `SEQUENCE_LENGTH` | `60` | Lookback window (days) per input sample |
| `TRAIN_SPLIT` | `0.8` | Fraction of data used for training |
| `LSTM_HIDDEN_SIZE` | `64` | Hidden units in each LSTM layer |
| `LSTM_NUM_LAYERS` | `2` | Number of stacked LSTM layers |
| `LSTM_DROPOUT` | `0.2` | Dropout between LSTM layers |
| `LSTM_EPOCHS` | `50` | Training epochs |
| `LSTM_LR` | `0.001` | Adam optimizer learning rate |
| `BATCH_SIZE` | `64` | Mini-batch size |
| `DATALOADER_WORKERS` | `0` | DataLoader workers (`0` = main process, most reproducible) |

---

## 🧠 Models Explained

### LSTM (Long Short-Term Memory)

A recurrent neural network architecture designed for **sequential data**. It processes a sliding window of 60 days of features — Close price, SMA-7, SMA-30, volatility, and RSI — and predicts the **next day's closing price**. The 2-layer architecture with dropout helps capture both short-term and longer-term price patterns while reducing overfitting.

```
Input (60 × 5) → LSTM Layer 1 (hidden=64) → Dropout(0.2) → LSTM Layer 2 (hidden=64) → FC → Price
```

### Linear Regression (Baseline)

A simple linear model that takes the same 60-day window, **flattens** it into a single feature vector (60 × 5 = **300 features**), and learns a direct linear mapping to the next day's close price. This serves as a baseline to quantify how much the LSTM's non-linear sequence modelling actually helps.

```
Input (60 × 5) → Flatten (300) → Linear → Price
```

---

## 🛠️ Tech Stack

<div align="center">

| Category | Technology |
|:---:|:---:|
| **Language** | ![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) |
| **Deep Learning** | ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) |
| **Machine Learning** | ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) |
| **Data** | ![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) |
| **Visualization** | ![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square&logo=matplotlib&logoColor=white) |
| **Web Dashboard** | ![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white) |
| **Data Source** | ![Yahoo Finance](https://img.shields.io/badge/Yahoo_Finance-6001D2?style=flat-square&logo=yahoo&logoColor=white) |

</div>

---

## 📁 Output Files

Every run generates files in the `output/` directory:

| File | Description |
|---|---|
| `output/features.png` | SMA, volatility, RSI overview chart |
| `output/predictions.png` | LSTM vs Linear Regression backtesting |
| `output/forecast_{ticker}.png` | Future price forecast with confidence band |
| `output/signals_{ticker}.png` | Price chart with BUY/SELL/HOLD overlay |
| `output/accuracy_{ticker}.png` | 4-panel accuracy tracker chart |
| `output/comparison.png` | Multi-ticker Sharpe / drawdown / return chart |
| `output/run_metadata.json` | Full run record including signals, risk, forecast |
| `output/accuracy_log_{ticker}.csv` | Per-day prediction accuracy log |
| `output/accuracy_summary_{ticker}.json` | Prediction accuracy summary stats |
| `output/comparison_results.json` | Multi-ticker comparison results |
| `output/accuracy_report_{ticker}.html` | Interactive HTML accuracy report |
| `output/monitor_state.json` | Latest live monitor snapshot for all watched tickers |
| `output/monitor_config.json` | Persisted live monitor watchlist + settings |
| `output/monitor_history.jsonl.gz` | Active compressed monitor event history |
| `output/monitor_history_YYYY-MM.jsonl.gz` | Rotated monthly monitor history archives |
| `output/monitor_commands.jsonl` | Manual retrain / refresh command queue from the dashboard |
| `output/monitor_models/*.pkl` | Serialized per-ticker intraday model bundles |

<details>
<summary><b>📄 Example <code>run_metadata.json</code></b></summary>

```json
{
  "timestamp": "2026-03-25T02:20:03.854929+00:00",
  "ticker": "AAPL",
  "date_range": { "start": "2020-01-01", "end": "2025-01-01" },
  "seed": 42,
  "device_mode": "fast",
  "device": "mps",
  "device_reason": "Fast mode — MPS (Apple Silicon GPU) enabled for all models",
  "platform": {
    "system": "Darwin",
    "machine": "arm64",
    "python": "3.14.3",
    "torch": "2.11.0"
  },
  "hyperparameters": {
    "sequence_length": 60,
    "train_split": 0.8,
    "batch_size": 64,
    "lstm_hidden_size": 64,
    "lstm_num_layers": 2,
    "lstm_dropout": 0.2,
    "lstm_epochs": 50,
    "lstm_lr": 0.001
  },
  "results": {
    "lstm": { "mae": 76.18, "rmse": 77.88 },
    "linear_regression": { "mae": 2.59, "rmse": 3.28 }
  },
  "forecast": {
    "days": 30,
    "mean_final_price": 103412.88,
    "lower_bound": 98201.14,
    "upper_bound": 108624.62
  },
  "signals": {
    "composite": "BUY",
    "rsi": 42.1,
    "sma_crossover": "bullish",
    "lstm_trend": "UP"
  },
  "risk": {
    "sharpe_ratio": 1.84,
    "max_drawdown": -0.234,
    "annualized_volatility": 0.312,
    "win_rate": 0.542
  }
}
```

</details>

---

## 🎯 Accuracy Tracker

Every run automatically logs prediction accuracy and generates
an interactive HTML report viewable in any browser.

### What it tracks

| Metric | Description |
|---|---|
| Direction Accuracy | % of days the model predicted UP/DOWN correctly |
| Within 1% | % of predictions within 1% of the actual price |
| Within 5% | % of predictions within 5% of the actual price |
| Mean % Error | Average prediction error as a percentage |
| Best Day | Date with the lowest absolute prediction error |
| Worst Day | Date with the highest absolute prediction error |

### Output files

| File | Description |
|---|---|
| output/accuracy_log_{ticker}.csv | Full per-day prediction log |
| output/accuracy_summary_{ticker}.json | Summary stats as JSON |
| output/accuracy_{ticker}.png | 2-panel Matplotlib chart |
| output/accuracy_report_{ticker}.html | Interactive HTML report |

### Interactive HTML report

The self-contained HTML report (no server needed, opens in any
browser) includes:
- Summary stat tiles color-coded by performance threshold
- Chart.js actual vs predicted price line chart
- Chart.js daily % error bar chart with ±1% and ±5% bands
- Full scrollable sortable log table with green/red row
  coloring per correct/incorrect direction prediction

Open directly:
```
open output/accuracy_report_AAPL.html
```

Or via the dashboard at localhost:5050 under Accuracy Reports.

### Sample terminal output

```
────────────────────────────────────────────
Accuracy Metric                       Value
────────────────────────────────────────────
Direction Accuracy                   54.32%
Within 1%                             8.91%
Within 5%                            41.23%
Mean % Error                          3.21%
Best Day                         2024-03-14
Worst Day                        2023-10-26
────────────────────────────────────────────
```

![Accuracy Tracker](docs/images/accuracy.png)

---

## 📋 Changelog

### v0.3.0 (2026-03-25)
- Added a local single-user **intraday advisory monitor** via `--monitor`
- Added persisted **watchlist/config/history/model** artifacts under `output/`
- Added a **hybrid advisory score** combining LSTM, direction, and regime/move signals
- Added **anti-flapping** confirmation logic for live BUY/SELL transitions
- Reworked the Flask dashboard into a **live-first** UI with watchlist management, history, and manual retrain actions
- Added new CLI flags: `--monitor`, `--watchlist`, `--monitor-config`, `--retrain-now`

### v0.2.0 (2026-03-25)
- Added forward-looking forecasting with Monte Carlo Dropout confidence intervals (`--forecast-days`)
- Added composite BUY/SELL/HOLD investment signals (`--invest-report`)
- Added portfolio risk metrics: Sharpe ratio, max drawdown, annualized volatility, win rate
- Added prediction accuracy tracker with direction accuracy, within-1%/5% error rates, and per-day log
- Added multi-ticker comparison mode (`--tickers`)
- Added dark-themed Flask web dashboard (`--dashboard`, port 5050)
- Added intraday data support: 1m, 5m, 15m, 30m, 1h (`--interval`)
- Extended `run_metadata.json` with forecast, signals, risk, accuracy

### v0.1.0 (2026-03-25)
- Initial release: LSTM + Linear Regression backtesting pipeline
- Yahoo Finance data ingestion, SMA/RSI/Volatility features
- MAE/RMSE evaluation, prediction charts, run metadata JSON
- Apple Silicon MPS support, reproducible seeding

---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built by [Akash Kalita](https://github.com/akashkalita1)** · UC Irvine · Computer Science

*If this project helped you, consider giving it a ⭐*

</div>

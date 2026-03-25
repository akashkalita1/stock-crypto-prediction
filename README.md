<div align="center">

# 📈 Stock & Crypto Price Predictor

### **LSTM Neural Network vs Linear Regression — Head-to-Head Backtesting**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![pandas](https://img.shields.io/badge/pandas-2.2+-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

<br>

A modular, end-to-end Python CLI application that predicts stock and cryptocurrency prices using a **2-layer LSTM** (PyTorch) and a **Linear Regression baseline** (scikit-learn). Fetches real data via Yahoo Finance, engineers technical indicators, trains both models, evaluates them head-to-head, and generates publication-quality backtesting charts.

**Built with hardware-aware defaults for Apple Silicon — reproducible by default.**

<br>

[Getting Started](#-getting-started) · [Usage](#-usage) · [How It Works](#-how-it-works) · [Results](#-sample-results) · [Configuration](#%EF%B8%8F-configuration)

---

</div>

## 🖼️ Sample Results

> Charts generated from a real run: `python main.py --ticker AAPL --start 2020-01-01 --end 2025-01-01`

### Predicted vs Actual Close Price (Test Set)

<p align="center">
  <img src="docs/images/predictions.png" alt="LSTM vs Linear Regression — AAPL Predicted vs Actual" width="100%">
</p>

### Feature Engineering Overview

<p align="center">
  <img src="docs/images/features.png" alt="Technical Indicators — SMA, Volatility, RSI" width="100%">
</p>

---

## ✨ Features

| | Feature | Details |
|:---:|---|---|
| 📊 | **Data Source** | Yahoo Finance — any valid ticker: stocks, crypto, ETFs |
| 🧮 | **Technical Indicators** | 7-day SMA, 30-day SMA, daily volatility, RSI (14-period) |
| 🧠 | **Deep Learning Model** | 2-layer LSTM with dropout (PyTorch) |
| 📏 | **Baseline Model** | Linear Regression on flattened windows (scikit-learn) |
| 📉 | **Evaluation** | MAE and RMSE on a chronological held-out test set |
| 📈 | **Visualization** | Predicted vs actual chart + 3-panel feature overview chart |
| 🍎 | **Hardware Aware** | Auto-detects CUDA / MPS / CPU — optimized for Apple Silicon |
| 🔒 | **Reproducible** | Seeded Python, NumPy, PyTorch — deterministic algorithms enabled |
| 💾 | **Run Metadata** | Every run saves seed, device, hyperparams, and metrics to JSON |

---

## 🏗️ Project Structure

```
stock-crypto-prediction/
├── main.py                  # CLI entry point — orchestrates the full pipeline
├── config.py                # Hyperparameters, device mode, and constants
├── hardware.py              # Device detection, seeding, deterministic config
├── data/
│   └── ingestion.py         # Fetches OHLCV data from Yahoo Finance
├── features/
│   └── engineering.py       # SMA, volatility, RSI feature engineering
├── models/
│   ├── lstm_model.py        # PyTorch LSTM definition, training & inference
│   └── baseline.py          # scikit-learn Linear Regression baseline
├── evaluation/
│   └── metrics.py           # MAE / RMSE computation and comparison table
├── visualization/
│   └── charts.py            # Matplotlib charts (predictions + features)
├── output/                  # Generated charts and run metadata (gitignored)
├── docs/images/             # Sample result images for this README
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

---

## 💻 Usage

```bash
python main.py --ticker <SYMBOL> [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--mode safe|fast]
```

| Argument | Required | Default | Description |
|:---|:---:|:---:|---|
| `--ticker` | **Yes** | — | Yahoo Finance ticker (e.g. `AAPL`, `BTC-USD`, `ETH-USD`) |
| `--start` | No | 5 years ago | Start date for historical data |
| `--end` | No | Today | End date for historical data |
| `--mode` | No | `safe` | `safe` = CPU (reproducible) · `fast` = MPS GPU |

### Examples

```bash
# 🪙 Bitcoin — 5 years of data, safe mode (default)
python main.py --ticker BTC-USD --start 2020-01-01 --end 2025-01-01

# 🍎 Apple stock — fast mode (uses MPS GPU on Apple Silicon)
python main.py --ticker AAPL --start 2020-01-01 --end 2025-01-01 --mode fast

# 💎 Ethereum — custom 3-year window
python main.py --ticker ETH-USD --start 2022-01-01 --end 2025-01-01

# 📊 S&P 500 ETF
python main.py --ticker SPY --start 2019-01-01 --end 2024-01-01
```

---

## 🔬 How It Works

```
┌─────────────────────────────────────────────────────────────────────┐
│                        PIPELINE OVERVIEW                            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   ① Seed Everything ──► ② Fetch OHLCV ──► ③ Feature Engineering    │
│          │                    │                     │                │
│     Python/NumPy/        Yahoo Finance         SMA-7, SMA-30,      │
│     PyTorch seeds        via yfinance          Volatility, RSI      │
│                                                     │                │
│   ④ Feature Chart ◄────────────────────────────────┘                │
│          │                                                           │
│   ⑤ Sequence Windowing (60-day lookback)                            │
│          │                                                           │
│   ⑥ Chronological Train/Test Split (80/20, no shuffle)             │
│          │                                                           │
│   ┌──────┴──────┐                                                   │
│   ▼             ▼                                                   │
│  LSTM        Linear Reg                                             │
│  (PyTorch)   (sklearn)                                              │
│   │             │                                                   │
│   └──────┬──────┘                                                   │
│          ▼                                                           │
│   ⑦ Evaluate (MAE / RMSE)                                          │
│          │                                                           │
│   ⑧ Prediction Chart + ⑨ Save Metadata (JSON)                      │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Step-by-step

| Step | What Happens |
|:---:|---|
| **1** | **Seed everything** — pins Python, NumPy, and PyTorch random generators |
| **2** | **Data ingestion** — downloads daily OHLCV data for the specified ticker and date range |
| **3** | **Feature engineering** — computes SMA-7, SMA-30, daily volatility, and RSI; drops incomplete rows |
| **4** | **Feature overview chart** — saves a 3-panel chart (price + SMAs, volatility, RSI) to `output/features.png` |
| **5** | **Sequence windowing** — creates 60-day lookback windows for both models |
| **6** | **Chronological split** — 80% train / 20% test, no shuffling (prevents data leakage) |
| **7** | **Model training** — trains the LSTM (50 epochs) and fits Linear Regression on the same data |
| **8** | **Evaluation** — prints a side-by-side MAE and RMSE comparison table |
| **9** | **Predictions chart** — plots actual vs predicted prices, saved to `output/predictions.png` |
| **10** | **Save metadata** — writes `output/run_metadata.json` with full run details |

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

[viz] Saved output/predictions.png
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
| **Data Source** | ![Yahoo Finance](https://img.shields.io/badge/Yahoo_Finance-6001D2?style=flat-square&logo=yahoo&logoColor=white) |

</div>

---

## 📁 Output Files

Every run generates three files in the `output/` directory:

| File | Description |
|:---|---|
| `output/features.png` | 3-panel chart: price + moving averages, volatility, RSI |
| `output/predictions.png` | LSTM and Linear Regression predictions overlaid on actual prices |
| `output/run_metadata.json` | Full run record — seed, device, hyperparameters, metrics |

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
  }
}
```

</details>

---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built by [Akash Kalita](https://github.com/akashkalita1)** · UC Irvine · Computer Science

*If this project helped you, consider giving it a ⭐*

</div>

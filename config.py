"""
Central configuration for the Stock & Crypto Price Predictor.
All hyperparameters, hardware settings, and constants live here so they
can be tuned in one place.
"""

# ── Reproducibility ─────────────────────────────────────────────────────────
SEED = 42

# ── Device Mode ─────────────────────────────────────────────────────────────
# "safe"  → forces CPU for LSTM (recurrent ops are numerically unstable on
#            MPS as of PyTorch 2.x).  Best for reproducibility & portfolios.
# "fast"  → allows MPS for all models when available.  Higher throughput but
#            results may vary across runs on Apple Silicon.
DEVICE_MODE = "safe"

# ── Data ────────────────────────────────────────────────────────────────────
FEATURE_COLUMNS = ["Close", "SMA_7", "SMA_30", "Volatility", "RSI"]
TARGET_COLUMN = "Close"

# ── Train / Test Split ──────────────────────────────────────────────────────
TRAIN_SPLIT = 0.8

# ── Sequence Windowing ──────────────────────────────────────────────────────
SEQUENCE_LENGTH = 60  # number of past days each sample looks back

# ── LSTM Hyperparameters ────────────────────────────────────────────────────
LSTM_HIDDEN_SIZE = 64
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.2
LSTM_EPOCHS = 50
LSTM_LR = 0.001
BATCH_SIZE = 64  # tuned for 24 GB unified memory (small sequences, fits easily)
DATALOADER_WORKERS = 0  # 0 = main-process loading — most reproducible on macOS

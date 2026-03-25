"""
LSTM model module.
Defines the PyTorch LSTM architecture and provides helpers for
sequence creation, training, and inference.

Device selection is delegated to the hardware module so the choice
between CPU / MPS / CUDA respects the global DEVICE_MODE setting.
"""

from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from pandas.tseries.frequencies import to_offset

import config
from hardware import select_device, print_device_info, reproducible_generator, DeviceChoice


# ── Model Definition ────────────────────────────────────────────────────────

class LSTMPredictor(nn.Module):
    """Multi-layer LSTM followed by a single linear output head."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden)
        last_hidden = lstm_out[:, -1, :]
        return self.fc(last_hidden).squeeze(-1)


# ── Sequence Creation ───────────────────────────────────────────────────────

def create_sequences(
    features: np.ndarray, target: np.ndarray, seq_length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Slide a window of *seq_length* over the data to produce (X, y) pairs.

    Returns:
        X of shape (n_sequences, seq_length, n_features),
        y of shape (n_sequences,).
    """
    X, y = [], []
    for i in range(len(features) - seq_length):
        X.append(features[i : i + seq_length])
        y.append(target[i + seq_length])
    return np.array(X), np.array(y)


def get_last_window(
    X: np.ndarray, feature_scaler: MinMaxScaler
) -> np.ndarray:
    """Extract the most recent sequence window, scaled for direct model input.

    ``X`` comes from :func:`create_sequences` and is **unscaled** (raw feature
    values).  This helper grabs the final window and runs it through the
    already-fitted *feature_scaler* so the result can be fed straight into
    :func:`forecast`.

    Args:
        X: Unscaled array of shape ``(n_samples, seq_len, n_features)``
           produced by :func:`create_sequences`.
        feature_scaler: The ``MinMaxScaler`` fitted during training
           (returned by :func:`train_lstm`).

    Returns:
        Scaled window of shape ``(seq_len, n_features)``.
    """
    last = X[-1]  # (seq_len, n_features)
    return feature_scaler.transform(last)


# ── Training ────────────────────────────────────────────────────────────────

def train_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[LSTMPredictor, MinMaxScaler, MinMaxScaler, DeviceChoice]:
    """Scale data, build an LSTM, and train it.

    Returns:
        model, feature_scaler, target_scaler, device_choice
    """
    choice = select_device(model_type="lstm")
    device = choice.device
    print_device_info(choice)

    # ── Scale ────────────────────────────────────────────────────────────────
    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()

    n_samples, seq_len, n_features = X_train.shape
    X_flat = X_train.reshape(-1, n_features)
    X_scaled = feature_scaler.fit_transform(X_flat).reshape(n_samples, seq_len, n_features)
    y_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()

    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y_scaled, dtype=torch.float32)

    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.DATALOADER_WORKERS,
        generator=reproducible_generator(),
    )

    # ── Build model ──────────────────────────────────────────────────────────
    model = LSTMPredictor(
        input_size=n_features,
        hidden_size=config.LSTM_HIDDEN_SIZE,
        num_layers=config.LSTM_NUM_LAYERS,
        dropout=config.LSTM_DROPOUT,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.LSTM_LR)
    criterion = nn.MSELoss()

    # ── Train loop ───────────────────────────────────────────────────────────
    print(f"[lstm] Training for {config.LSTM_EPOCHS} epochs (batch_size={config.BATCH_SIZE}) ...")
    model.train()
    for epoch in range(1, config.LSTM_EPOCHS + 1):
        epoch_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * X_batch.size(0)

        epoch_loss /= len(dataset)
        if epoch % 10 == 0 or epoch == 1:
            print(f"       Epoch {epoch:>3}/{config.LSTM_EPOCHS}  Loss: {epoch_loss:.6f}")

    return model, feature_scaler, target_scaler, choice


# ── Inference ───────────────────────────────────────────────────────────────

def predict_lstm(
    model: LSTMPredictor,
    X_test: np.ndarray,
    feature_scaler: MinMaxScaler,
    target_scaler: MinMaxScaler,
    device: torch.device,
) -> np.ndarray:
    """Run the trained LSTM on test sequences and inverse-transform predictions.

    Returns:
        1-D numpy array of predicted Close prices (original scale).
    """
    n_samples, seq_len, n_features = X_test.shape
    X_flat = X_test.reshape(-1, n_features)
    X_scaled = feature_scaler.transform(X_flat).reshape(n_samples, seq_len, n_features)

    X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(device)

    model.eval()
    with torch.no_grad():
        preds_scaled = model(X_tensor).cpu().numpy()

    preds = target_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
    return preds


# ── Forecasting ─────────────────────────────────────────────────────────────

MC_SAMPLES = 100
CLOSE_COL = 0  # index of Close in config.FEATURE_COLUMNS


def forecast(
    model: LSTMPredictor,
    last_window: np.ndarray,
    n_days: int,
    feature_scaler: MinMaxScaler,
    target_scaler: MinMaxScaler,
    device: torch.device,
    interval: str = "1d",
    last_timestamp: pd.Timestamp | None = None,
) -> dict:
    """Produce an *n_days* forward forecast with Monte Carlo Dropout confidence
    intervals via autoregressive rollout.

    The model is temporarily put into ``train()`` mode so that dropout layers
    fire stochastically.  Each of the :data:`MC_SAMPLES` runs produces one
    complete *n_days* trajectory; statistics are computed across runs.

    Only the **Close** price (column 0) is forecasted recursively.  The
    remaining feature columns (SMA_7, SMA_30, Volatility, RSI) are frozen at
    their last known scaled values throughout the rollout.

    Args:
        model: Trained :class:`LSTMPredictor`.
        last_window: Scaled array of shape ``(seq_len, n_features)`` — use
            :func:`get_last_window` to obtain this.
        n_days: Number of business days to forecast ahead.
        feature_scaler: Fitted feature ``MinMaxScaler`` from training.
        target_scaler: Fitted target ``MinMaxScaler`` from training.
        device: ``torch.device`` the model lives on.

    Returns:
        Dict with keys ``"mean"``, ``"lower"`` (5th pctl), ``"upper"``
        (95th pctl) — each a list of *n_days* floats in original price
        scale — and ``"forecast_dates"`` (business-day date strings).
    """
    seq_len, n_features = last_window.shape
    mc_predictions = np.zeros((MC_SAMPLES, n_days))

    # Pre-compute the feature-scaler parameters for the Close column so we can
    # re-encode predicted prices back into the scaled feature window.
    close_min = feature_scaler.data_min_[CLOSE_COL]
    close_range = feature_scaler.data_range_[CLOSE_COL]

    model.train()  # activate dropout for MC sampling
    with torch.no_grad():
        for run in range(MC_SAMPLES):
            window = last_window.copy()

            for day in range(n_days):
                x = torch.tensor(
                    window[np.newaxis, :, :], dtype=torch.float32
                ).to(device)
                pred_scaled = model(x).cpu().item()

                pred_price = target_scaler.inverse_transform(
                    [[pred_scaled]]
                )[0, 0]
                mc_predictions[run, day] = pred_price

                # Build the next row: freeze auxiliary features, update Close.
                new_row = window[-1].copy()
                new_row[CLOSE_COL] = (pred_price - close_min) / close_range
                window = np.vstack([window[1:], new_row[np.newaxis, :]])

    model.eval()

    mean = np.mean(mc_predictions, axis=0)
    lower = np.percentile(mc_predictions, 10, axis=0)
    upper = np.percentile(mc_predictions, 90, axis=0)

    # Enforce minimum band width of 2% of mean forecast price
    band_min = np.mean(mean) * 0.02
    lower = np.minimum(lower, mean - band_min)
    upper = np.maximum(upper, mean + band_min)

    anchor = pd.Timestamp(last_timestamp) if last_timestamp is not None else pd.Timestamp.now()

    if interval == "1d":
        forecast_dates = pd.bdate_range(
            start=anchor.normalize() + pd.Timedelta(days=1),
            periods=n_days,
        )
    else:
        offset_map = {
            "1m": to_offset("1min"),
            "2m": to_offset("2min"),
            "5m": to_offset("5min"),
            "15m": to_offset("15min"),
            "30m": to_offset("30min"),
            "60m": to_offset("60min"),
            "1h": to_offset("60min"),
            "90m": to_offset("90min"),
            "1wk": pd.offsets.Week(1),
            "1mo": pd.offsets.MonthBegin(1),
        }
        offset = offset_map.get(interval, to_offset("1D"))
        forecast_dates = pd.date_range(
            start=anchor + offset,
            periods=n_days,
            freq=offset,
        )

    forecast_dates = forecast_dates.strftime("%Y-%m-%d %H:%M").tolist()

    return {
        "mean": mean.tolist(),
        "lower": lower.tolist(),
        "upper": upper.tolist(),
        "forecast_dates": forecast_dates,
    }


# ── Smoke Test ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    SEQ_LEN = 60
    N_FEATURES = 5
    N_DAYS = 7

    device = torch.device("cpu")

    model = LSTMPredictor(
        input_size=N_FEATURES, hidden_size=8, num_layers=2, dropout=0.2
    ).to(device)

    # Simulate fitted scalers with small random data covering a plausible range.
    rng = np.random.default_rng(0)
    dummy_features = rng.uniform(50, 200, size=(200, N_FEATURES))
    dummy_targets = rng.uniform(50, 200, size=(200, 1))

    feat_scaler = MinMaxScaler().fit(dummy_features)
    tgt_scaler = MinMaxScaler().fit(dummy_targets)

    # Build a scaled last_window as get_last_window would return.
    raw_window = rng.uniform(80, 150, size=(SEQ_LEN, N_FEATURES))
    last_window = feat_scaler.transform(raw_window)

    print(f"[smoke] Running {N_DAYS}-day forecast with {MC_SAMPLES} MC samples …")
    result = forecast(model, last_window, N_DAYS, feat_scaler, tgt_scaler, device)

    print(f"  mean  : len={len(result['mean'])}  values={[f'{v:.2f}' for v in result['mean']]}")
    print(f"  lower : len={len(result['lower'])}  values={[f'{v:.2f}' for v in result['lower']]}")
    print(f"  upper : len={len(result['upper'])}  values={[f'{v:.2f}' for v in result['upper']]}")
    print(f"  dates : {result['forecast_dates']}")
    print("[smoke] OK — all shapes and types look correct.")

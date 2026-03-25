"""
LSTM model module.
Defines the PyTorch LSTM architecture and provides helpers for
sequence creation, training, and inference.

Device selection is delegated to the hardware module so the choice
between CPU / MPS / CUDA respects the global DEVICE_MODE setting.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler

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

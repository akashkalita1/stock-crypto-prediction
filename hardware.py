"""
Hardware-aware setup for reproducible training.

Handles:
  - Seeding Python, NumPy, and PyTorch for deterministic runs.
  - Selecting the right device per model type (LSTM vs feedforward).
  - Enabling PyTorch deterministic algorithms where possible.
  - Building a metadata dict that records every run's environment.
"""

import os
import platform
import random
from datetime import datetime, timezone

import numpy as np
import torch

import config


# ── Seeding ─────────────────────────────────────────────────────────────────

def seed_everything(seed: int = config.SEED) -> None:
    """Pin all random generators so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Deterministic cuDNN (CUDA) and MPS ops where PyTorch supports it.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(mode=True, warn_only=True)


# ── Device Selection ────────────────────────────────────────────────────────

class DeviceChoice:
    """Wraps a torch.device with the human-readable reason it was selected."""

    def __init__(self, device: torch.device, reason: str):
        self.device = device
        self.reason = reason

    def __repr__(self) -> str:
        return f"DeviceChoice({self.device}, reason={self.reason!r})"


def select_device(model_type: str = "lstm") -> DeviceChoice:
    """Pick the best device for *model_type* given the current DEVICE_MODE.

    Args:
        model_type: "lstm" or "feedforward".  LSTM forces CPU in safe mode
                    because MPS has known numerical issues with recurrent ops.

    Returns:
        DeviceChoice carrying both the torch.device and an explanation string.
    """
    mode = config.DEVICE_MODE

    if torch.cuda.is_available():
        return DeviceChoice(
            torch.device("cuda"),
            "CUDA GPU detected — fastest and numerically stable",
        )

    mps_available = (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    )

    if mode == "fast" and mps_available:
        return DeviceChoice(
            torch.device("mps"),
            "Fast mode — MPS (Apple Silicon GPU) enabled for all models",
        )

    if mode == "safe" and mps_available and model_type != "lstm":
        return DeviceChoice(
            torch.device("mps"),
            "Safe mode — MPS allowed for feedforward / preprocessing (stable ops)",
        )

    reason = (
        "Safe mode — CPU forced for LSTM (MPS recurrent ops are numerically unstable)"
        if mps_available and model_type == "lstm"
        else "No GPU detected — using CPU"
    )
    return DeviceChoice(torch.device("cpu"), reason)


def print_device_info(choice: DeviceChoice) -> None:
    """Pretty-print the selected device and why it was chosen."""
    print(f"[hardware] Device : {choice.device}")
    print(f"[hardware] Reason : {choice.reason}")
    print(f"[hardware] Mode   : {config.DEVICE_MODE}")


# ── DataLoader Reproducibility ──────────────────────────────────────────────

def reproducible_generator(seed: int = config.SEED) -> torch.Generator:
    """Return a seeded Generator for DataLoader shuffle determinism."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


# ── Run Metadata ────────────────────────────────────────────────────────────

def build_run_metadata(
    ticker: str,
    start: str,
    end: str,
    device_choice: DeviceChoice,
    lstm_metrics: dict,
    lr_metrics: dict,
) -> dict:
    """Collect everything worth recording about a single run."""
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ticker": ticker,
        "date_range": {"start": start, "end": end},
        "seed": config.SEED,
        "device_mode": config.DEVICE_MODE,
        "device": str(device_choice.device),
        "device_reason": device_choice.reason,
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "hyperparameters": {
            "sequence_length": config.SEQUENCE_LENGTH,
            "train_split": config.TRAIN_SPLIT,
            "batch_size": config.BATCH_SIZE,
            "lstm_hidden_size": config.LSTM_HIDDEN_SIZE,
            "lstm_num_layers": config.LSTM_NUM_LAYERS,
            "lstm_dropout": config.LSTM_DROPOUT,
            "lstm_epochs": config.LSTM_EPOCHS,
            "lstm_lr": config.LSTM_LR,
        },
        "results": {
            "lstm": lstm_metrics,
            "linear_regression": lr_metrics,
        },
    }

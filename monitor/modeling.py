"""Model training, persistence, and inference helpers for the monitor."""

from __future__ import annotations

import copy
import os
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from hardware import select_device
from models.lstm_model import (
    LSTMPredictor,
    create_sequences,
    forecast,
    get_last_window,
    predict_lstm,
    train_lstm,
)
from monitor.config import normalize_asset_type, normalize_interval, utc_now_iso
from monitor.features import build_monitor_feature_frame, monitor_feature_columns


def _flatten_sequences(sequences: np.ndarray) -> np.ndarray:
    return sequences.reshape(sequences.shape[0], -1)


def _safe_probability(model: Any, flat_row: np.ndarray) -> float:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(flat_row)
        classes = getattr(model, "classes_", None)
        if classes is not None and len(classes) > 1:
            class_index = int(np.argmax(classes))
            if 1 in list(classes):
                class_index = list(classes).index(1)
            return float(probabilities[0, class_index])
        return float(probabilities[0, -1])
    prediction = model.predict(flat_row)
    return float(np.clip(prediction[0], 0.0, 1.0))


def _prepare_target_series(frame: pd.DataFrame, column: str) -> np.ndarray:
    return frame[column].to_numpy(dtype=float)


@dataclass
class IntradayModelBundle:
    """Serialized monitor models for a single ticker/interval pair."""

    ticker: str
    asset_type: str
    interval: str
    feature_columns: list[str]
    seq_length: int
    trained_at: str
    device_name: str
    training_summary: dict[str, Any] = field(default_factory=dict)
    direction_model: Any = None
    move_model: Any = None
    lstm_model: LSTMPredictor | None = None
    lstm_feature_scaler: Any = None
    lstm_target_scaler: Any = None
    lstm_init: dict[str, Any] = field(default_factory=dict)

    def to_artifact(self) -> dict[str, Any]:
        if self.lstm_model is None:
            raise ValueError("LSTM model is missing from bundle.")
        return {
            "ticker": self.ticker,
            "asset_type": self.asset_type,
            "interval": self.interval,
            "feature_columns": list(self.feature_columns),
            "seq_length": self.seq_length,
            "trained_at": self.trained_at,
            "device_name": self.device_name,
            "training_summary": copy.deepcopy(self.training_summary),
            "direction_model": self.direction_model,
            "move_model": self.move_model,
            "lstm_state_dict": self.lstm_model.state_dict(),
            "lstm_init": dict(self.lstm_init),
            "lstm_feature_scaler": self.lstm_feature_scaler,
            "lstm_target_scaler": self.lstm_target_scaler,
        }

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            pickle.dump(self.to_artifact(), handle)
        return path

    @classmethod
    def from_artifact(cls, artifact: dict[str, Any]) -> "IntradayModelBundle":
        lstm_init = dict(artifact.get("lstm_init", {}))
        model = LSTMPredictor(**lstm_init)
        model.load_state_dict(artifact["lstm_state_dict"])
        model.eval()
        return cls(
            ticker=artifact["ticker"],
            asset_type=artifact["asset_type"],
            interval=artifact["interval"],
            feature_columns=list(artifact["feature_columns"]),
            seq_length=int(artifact["seq_length"]),
            trained_at=artifact["trained_at"],
            device_name=artifact.get("device_name", "cpu"),
            training_summary=dict(artifact.get("training_summary", {})),
            direction_model=artifact["direction_model"],
            move_model=artifact["move_model"],
            lstm_model=model,
            lstm_feature_scaler=artifact["lstm_feature_scaler"],
            lstm_target_scaler=artifact["lstm_target_scaler"],
            lstm_init=lstm_init,
        )

    @classmethod
    def load(cls, path: str) -> "IntradayModelBundle":
        with open(path, "rb") as handle:
            artifact = pickle.load(handle)
        return cls.from_artifact(artifact)

    @property
    def device(self) -> torch.device:
        return torch.device(self.device_name)

    @property
    def model_age_minutes(self) -> float | None:
        try:
            trained_at = datetime.fromisoformat(self.trained_at.replace("Z", "+00:00"))
            now = datetime.utcnow().replace(tzinfo=trained_at.tzinfo)
            return round((now - trained_at).total_seconds() / 60.0, 2)
        except Exception:
            return None

    def predict_latest(self, frame: pd.DataFrame) -> dict[str, Any]:
        """Return the model outputs needed by the monitor scorer."""

        if self.lstm_model is None:
            raise ValueError("Bundle is missing an LSTM model.")
        missing_columns = [column for column in self.feature_columns if column not in frame.columns]
        if missing_columns:
            feature_frame = build_monitor_feature_frame(
                frame,
                interval=self.interval,
                asset_type=self.asset_type,
            )
        else:
            feature_frame = frame.copy()
        feature_frame = feature_frame[self.feature_columns].copy()
        features = feature_frame.to_numpy(dtype=float)
        if len(feature_frame) <= self.seq_length:
            raise ValueError(
                f"Not enough rows to build a {self.seq_length}-bar sequence."
            )

        X, _ = create_sequences(features, feature_frame["Close"].to_numpy(dtype=float), self.seq_length)
        last_window = X[-1:]
        flat_last = _flatten_sequences(last_window)
        device = self.device

        direction_prob = _safe_probability(self.direction_model, flat_last)
        move_prediction = float(self.move_model.predict(flat_last)[0])
        lstm_input = get_last_window(X, self.lstm_feature_scaler)
        lstm_forecast_dict = forecast(
            self.lstm_model,
            lstm_input,
            1,
            self.lstm_feature_scaler,
            self.lstm_target_scaler,
            device,
            interval=self.interval,
            last_timestamp=feature_frame.index[-1],
        )
        current_close = float(feature_frame["Close"].iloc[-1])
        lstm_forecast_price = float(lstm_forecast_dict["mean"][0])
        latest_row = feature_frame.iloc[-1].to_dict()

        return {
            "ticker": self.ticker,
            "asset_type": self.asset_type,
            "interval": self.interval,
            "current_close": current_close,
            "last_bar_time": frame.index[-1].isoformat(),
            "direction_prob_up": float(direction_prob),
            "move_prediction": move_prediction,
            "lstm_forecast_price": lstm_forecast_price,
            "lstm_forecast_dict": lstm_forecast_dict,
            "latest_row": latest_row,
        }


def _train_direction_model(X_train: np.ndarray, y_train: np.ndarray) -> Any:
    y_values = np.asarray(y_train).astype(int)
    if len(np.unique(y_values)) < 2:
        model = DummyClassifier(strategy="most_frequent")
        model.fit(_flatten_sequences(X_train), y_values)
        return model
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    model.fit(_flatten_sequences(X_train), y_values)
    return model


def _train_move_model(X_train: np.ndarray, y_train: np.ndarray) -> Any:
    y_values = np.asarray(y_train).astype(float)
    if np.allclose(y_values, y_values[0]):
        model = DummyRegressor(strategy="mean")
        model.fit(_flatten_sequences(X_train), y_values)
        return model
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(_flatten_sequences(X_train), y_values)
    return model


def train_intraday_bundle(
    df: pd.DataFrame,
    *,
    ticker: str,
    asset_type: str,
    interval: str,
    seq_length: int | None = None,
) -> IntradayModelBundle:
    """Train the full monitor ensemble for one ticker/interval pair."""

    normalized_asset = normalize_asset_type(asset_type, ticker)
    normalized_interval = normalize_interval(interval)
    seq_length = seq_length or config.SEQUENCE_LENGTH

    feature_frame = build_monitor_feature_frame(
        df,
        interval=normalized_interval,
        asset_type=normalized_asset,
    )
    feature_columns = monitor_feature_columns()
    if len(feature_frame) <= seq_length + 5:
        raise ValueError(
            f"Not enough intraday data to train {ticker} on interval {normalized_interval}."
        )

    feature_matrix = feature_frame[feature_columns].to_numpy(dtype=float)
    target_close = _prepare_target_series(feature_frame, "Next_Close")
    target_direction = feature_frame["Direction_Target"].to_numpy(dtype=int)
    target_move = feature_frame["Next_Return"].to_numpy(dtype=float)

    X, y = create_sequences(feature_matrix, target_close, seq_length)
    _, y_direction = create_sequences(feature_matrix, target_direction, seq_length)
    _, y_move = create_sequences(feature_matrix, target_move, seq_length)

    split_idx = max(int(len(X) * 0.8), 1)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    y_direction_train, y_direction_test = y_direction[:split_idx], y_direction[split_idx:]
    y_move_train, y_move_test = y_move[:split_idx], y_move[split_idx:]

    lstm_model, lstm_feature_scaler, lstm_target_scaler, device_choice = train_lstm(
        X_train,
        y_train,
    )

    direction_model = _train_direction_model(X_train, y_direction_train)
    move_model = _train_move_model(X_train, y_move_train)

    # Holdout metrics are light-weight diagnostics for the stored bundle.
    lstm_predictions = predict_lstm(
        lstm_model,
        X_test,
        lstm_feature_scaler,
        lstm_target_scaler,
        device_choice.device,
    ) if len(X_test) else np.array([])
    direction_predictions = (
        direction_model.predict(_flatten_sequences(X_test)) if len(X_test) else np.array([])
    )
    move_predictions = (
        move_model.predict(_flatten_sequences(X_test)) if len(X_test) else np.array([])
    )

    training_summary: dict[str, Any] = {
        "rows": int(len(feature_frame)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "sequence_length": int(seq_length),
        "lstm_mae": round(float(mean_absolute_error(y_test, lstm_predictions)), 4) if len(X_test) else None,
        "lstm_rmse": round(float(np.sqrt(mean_squared_error(y_test, lstm_predictions))), 4) if len(X_test) else None,
        "direction_accuracy": round(float(accuracy_score(y_direction_test, direction_predictions)), 4) if len(X_test) else None,
        "move_mae": round(float(mean_absolute_error(y_move_test, move_predictions)), 4) if len(X_test) else None,
        "feature_columns": feature_columns,
    }

    bundle = IntradayModelBundle(
        ticker=ticker.upper(),
        asset_type=normalized_asset,
        interval=normalized_interval,
        feature_columns=feature_columns,
        seq_length=seq_length,
        trained_at=utc_now_iso(),
        device_name=str(device_choice.device),
        training_summary=training_summary,
        direction_model=direction_model,
        move_model=move_model,
        lstm_model=lstm_model,
        lstm_feature_scaler=lstm_feature_scaler,
        lstm_target_scaler=lstm_target_scaler,
        lstm_init={
            "input_size": len(feature_columns),
            "hidden_size": config.LSTM_HIDDEN_SIZE,
            "num_layers": config.LSTM_NUM_LAYERS,
            "dropout": config.LSTM_DROPOUT,
        },
    )
    return bundle


def save_monitor_bundle(bundle: IntradayModelBundle, path: str) -> str:
    return bundle.save(path)


def load_monitor_bundle(path: str) -> IntradayModelBundle:
    return IntradayModelBundle.load(path)

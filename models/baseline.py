"""
Linear Regression baseline model.
Uses the same sequence windowing as the LSTM so the comparison is fair:
each sample is a flattened window of (seq_length * n_features) values.
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler


def train_linear_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[LinearRegression, MinMaxScaler, MinMaxScaler]:
    """Fit a Linear Regression on flattened sequence windows.

    Args:
        X_train: shape (n_samples, seq_length, n_features).
        y_train: shape (n_samples,).

    Returns:
        model:          Fitted LinearRegression.
        feature_scaler: Fitted MinMaxScaler for the flattened feature matrix.
        target_scaler:  Fitted MinMaxScaler for the target column.
    """
    n_samples = X_train.shape[0]
    X_flat = X_train.reshape(n_samples, -1)

    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()

    X_scaled = feature_scaler.fit_transform(X_flat)
    y_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()

    model = LinearRegression()
    model.fit(X_scaled, y_scaled)

    print("[lr] Linear Regression fitted.")
    return model, feature_scaler, target_scaler


def predict_linear_regression(
    model: LinearRegression,
    X_test: np.ndarray,
    feature_scaler: MinMaxScaler,
    target_scaler: MinMaxScaler,
) -> np.ndarray:
    """Predict using the trained Linear Regression and inverse-transform.

    Args:
        X_test: shape (n_samples, seq_length, n_features).

    Returns:
        1-D numpy array of predicted Close prices (original scale).
    """
    n_samples = X_test.shape[0]
    X_flat = X_test.reshape(n_samples, -1)

    X_scaled = feature_scaler.transform(X_flat)
    preds_scaled = model.predict(X_scaled)

    preds = target_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
    return preds

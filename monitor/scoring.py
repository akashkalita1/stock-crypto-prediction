"""Hybrid advisory scoring and anti-flapping logic."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from monitor.config import refresh_policy_for_interval, utc_now_iso
from monitor.modeling import IntradayModelBundle
from monitor.sentiment import NeutralSentimentProvider, SentimentProvider
from monitor.types import SentimentSnapshot, TickerState


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -12.0, 12.0))))


def _bounded_score(value: float, scale: float = 1.0) -> float:
    if scale == 0:
        return 0.5
    return _sigmoid(value / scale)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(parsed):
        return default
    return parsed


def _regime_probability(
    latest_row: dict[str, Any],
    move_prediction: float,
) -> tuple[float, list[str]]:
    reasons: list[str] = []
    slope = _safe_float(latest_row.get("Trend_Slope_5", 0.0))
    vwap_distance = _safe_float(latest_row.get("VWAP_Distance", 0.0))
    session_distance = _safe_float(latest_row.get("Session_Open_Distance", 0.0))
    rsi = _safe_float(latest_row.get("RSI_14", 50.0), default=50.0)
    breakout = _safe_float(latest_row.get("Breakout_20", 0.0))
    volume_z = _safe_float(latest_row.get("Volume_Z", 0.0))
    volatility = abs(_safe_float(latest_row.get("Volatility_20", 0.0)))

    regime_score = (
        np.tanh(slope * 100.0) * 0.25
        + np.tanh(vwap_distance * 8.0) * 0.20
        + np.tanh(session_distance * 8.0) * 0.15
        + np.tanh((rsi - 50.0) / 15.0) * 0.20
        + np.tanh(breakout) * 0.10
        + np.tanh(volume_z / 3.0) * 0.10
    )
    move_component = float(np.tanh(move_prediction / max(volatility, 0.002)))
    regime_score = float(np.clip(regime_score * 0.65 + move_component * 0.35, -1.0, 1.0))
    reasons.append(f"regime score {regime_score:+.2f}")
    reasons.append(f"expected move {move_prediction:+.2%}")
    reasons.append(f"trend slope {slope:+.4f}")
    reasons.append(f"RSI {rsi:.1f}")
    reasons.append(f"volatility {volatility:.4f}")
    return (regime_score + 1.0) / 2.0, reasons


def _direction_probability(direction_prob_up: float) -> tuple[float, str]:
    bounded = float(np.clip(direction_prob_up, 0.0, 1.0))
    return bounded, f"direction model {bounded:.2f} bullish"


def _lstm_probability(current_close: float, lstm_forecast_price: float, latest_row: dict[str, Any]) -> tuple[float, str]:
    volatility = abs(_safe_float(latest_row.get("Volatility_20", 0.0)))
    scale = max(current_close * max(volatility, 0.002), current_close * 0.003)
    delta = lstm_forecast_price - current_close
    bullish = _bounded_score(delta, scale)
    return bullish, f"LSTM delta {delta:+.4f} ({delta / current_close:+.2%})"


def _sentiment_probability(snapshot: SentimentSnapshot) -> tuple[float, str]:
    bounded = float(np.clip(snapshot.score, -1.0, 1.0))
    return (bounded + 1.0) / 2.0, f"sentiment {bounded:+.2f} ({snapshot.status})"


def _combine_probabilities(
    direction_prob: float,
    lstm_prob: float,
    regime_prob: float,
    sentiment_prob: float | None,
) -> tuple[float, dict[str, float]]:
    weights = {
        "direction": 0.45,
        "lstm": 0.30,
        "regime": 0.20,
        "sentiment": 0.05,
    }
    components = {
        "direction": float(np.clip(direction_prob, 0.0, 1.0)),
        "lstm": float(np.clip(lstm_prob, 0.0, 1.0)),
        "regime": float(np.clip(regime_prob, 0.0, 1.0)),
    }
    if sentiment_prob is not None:
        components["sentiment"] = float(np.clip(sentiment_prob, 0.0, 1.0))
        total_weight = sum(weights.values())
    else:
        weights.pop("sentiment")
        total_weight = sum(weights.values())
    score = sum(components[name] * weight for name, weight in weights.items()) / total_weight
    return float(np.clip(score, 0.0, 1.0)), components


def apply_anti_flap(previous_state: TickerState | None, proposed_action: str) -> tuple[str, str | None, int]:
    """Require two consecutive non-hold bars before flipping from HOLD."""

    if proposed_action not in {"BUY", "SELL"}:
        return "HOLD", None, 0

    if previous_state is None:
        return "HOLD", proposed_action, 1

    if previous_state.action in {"BUY", "SELL"} and previous_state.action == proposed_action:
        return proposed_action, None, 0

    if previous_state.pending_action == proposed_action:
        pending_count = previous_state.pending_count + 1
    else:
        pending_count = 1

    if pending_count >= 2:
        return proposed_action, None, 0
    return "HOLD", proposed_action, pending_count


def score_intraday_bundle(
    bundle: IntradayModelBundle,
    frame: pd.DataFrame,
    *,
    previous_state: TickerState | None = None,
    sentiment_provider: SentimentProvider | None = None,
    current_time: datetime | None = None,
    sentiment_enabled: bool = True,
) -> TickerState:
    """Convert model outputs into an advisory-only action/state."""

    provider = sentiment_provider or NeutralSentimentProvider()
    current_time = current_time or datetime.utcnow()
    current_time_iso = current_time.isoformat(timespec="seconds") + "Z"

    predictions = bundle.predict_latest(frame)
    latest_row = predictions["latest_row"]
    current_close = _safe_float(predictions["current_close"], default=float("nan"))
    if not np.isfinite(current_close) or current_close <= 0:
        raise ValueError("latest close price is invalid for scoring")
    interval = predictions["interval"]
    asset_type = predictions["asset_type"]
    ticker = predictions["ticker"]

    direction_prob, direction_reason = _direction_probability(predictions["direction_prob_up"])
    lstm_prob, lstm_reason = _lstm_probability(
        current_close,
        _safe_float(predictions["lstm_forecast_price"], default=current_close),
        latest_row,
    )
    if sentiment_enabled:
        try:
            sentiment_snapshot = provider.fetch(
                ticker,
                interval=interval,
                asset_type=asset_type,
                as_of=current_time,
                context={"latest_row": latest_row},
            )
        except Exception:
            sentiment_snapshot = None
    else:
        sentiment_snapshot = SentimentSnapshot(score=0.0, status="sentiment disabled")
    if sentiment_snapshot is None:
        sentiment_snapshot = SentimentSnapshot(score=0.0, status="news unavailable")
    sentiment_prob = None if not sentiment_snapshot.available else _sentiment_probability(sentiment_snapshot)[0]
    sentiment_reason = _sentiment_probability(sentiment_snapshot)[1] if sentiment_snapshot.available else f"{sentiment_snapshot.status}"
    move_prediction = _safe_float(predictions["move_prediction"])
    regime_prob, regime_reasons = _regime_probability(latest_row, move_prediction)
    composite_score, components = _combine_probabilities(
        direction_prob,
        lstm_prob,
        regime_prob,
        sentiment_prob,
    )

    if composite_score >= 0.65:
        proposed_action = "BUY"
        proposed_stance = "BULLISH"
    elif composite_score <= 0.35:
        proposed_action = "SELL"
        proposed_stance = "BEARISH"
    else:
        proposed_action = "HOLD"
        proposed_stance = "NEUTRAL"

    action, pending_action, pending_count = apply_anti_flap(previous_state, proposed_action)
    if action == "HOLD" and proposed_action in {"BUY", "SELL"} and pending_count:
        proposed_stance = "NEUTRAL"
    elif action == "BUY":
        proposed_stance = "BULLISH"
    elif action == "SELL":
        proposed_stance = "BEARISH"
    else:
        proposed_stance = "NEUTRAL"

    policy = refresh_policy_for_interval(interval)
    next_infer_at = (current_time + pd.Timedelta(minutes=policy.infer_minutes)).isoformat()
    next_retrain_at = (current_time + pd.Timedelta(minutes=policy.retrain_minutes)).isoformat()

    last_bar_time = pd.Timestamp(predictions["last_bar_time"])
    freshness_seconds = max((pd.Timestamp(current_time) - last_bar_time).total_seconds(), 0.0)
    stale_limit_seconds = policy.infer_minutes * 60 + policy.buffer_seconds
    status = "ok"
    if freshness_seconds > stale_limit_seconds:
        proposed_action = "HOLD"
        proposed_stance = "NEUTRAL"
        action = "HOLD"
        pending_action = None
        pending_count = 0
        status = "stale"

    reasons = [
        direction_reason,
        lstm_reason,
        *regime_reasons,
        sentiment_reason,
        f"ensemble score {composite_score:.2f}",
    ]
    if proposed_action in {"BUY", "SELL"} and action == "HOLD":
        reasons.append("anti-flap: awaiting a second confirming bar")
    if status == "stale":
        reasons.append("stale data: degraded to HOLD")

    state = TickerState(
        ticker=ticker,
        asset_type=asset_type,
        interval=interval,
        enabled=True,
        action=action,
        stance=proposed_stance,
        confidence=round(float(composite_score), 4),
        reasons=reasons,
        components={
            **components,
            "lstm_forecast_price": float(predictions["lstm_forecast_price"]),
            "current_close": current_close,
            "composite_score": float(composite_score),
        },
        sentiment_score=round(float(sentiment_snapshot.score), 4),
        sentiment_status=sentiment_snapshot.status,
        freshness_seconds=round(float(freshness_seconds), 2),
        model_age_minutes=bundle.model_age_minutes,
        last_bar_time=predictions["last_bar_time"],
        last_observation_time=current_time_iso,
        last_update_time=current_time_iso,
        trained_at=bundle.trained_at,
        next_infer_at=next_infer_at,
        next_retrain_at=next_retrain_at,
        status=status,
        error=None,
        pending_action=pending_action,
        pending_count=pending_count,
        retrain_requested=False,
        model_version=f"{bundle.ticker}:{bundle.interval}:{bundle.trained_at}",
    )
    return state


def make_failure_state(
    bundle: IntradayModelBundle | None,
    ticker: str,
    asset_type: str,
    interval: str,
    *,
    error: Exception | str,
    previous_state: TickerState | None = None,
    current_time: datetime | None = None,
) -> TickerState:
    current_time = current_time or datetime.utcnow()
    current_time_iso = current_time.isoformat(timespec="seconds") + "Z"
    pending_action = previous_state.pending_action if previous_state else None
    pending_count = previous_state.pending_count if previous_state else 0
    return TickerState(
        ticker=ticker,
        asset_type=asset_type,
        interval=interval,
        enabled=True,
        action="HOLD",
        stance="NEUTRAL",
        confidence=0.0,
        reasons=["monitor error", str(error)],
        components={"error": str(error)},
        sentiment_score=0.0,
        sentiment_status="news unavailable",
        freshness_seconds=None,
        model_age_minutes=bundle.model_age_minutes if bundle else None,
        last_bar_time=previous_state.last_bar_time if previous_state else None,
        last_observation_time=current_time_iso,
        last_update_time=current_time_iso,
        trained_at=bundle.trained_at if bundle else None,
        next_infer_at=current_time_iso,
        next_retrain_at=current_time_iso,
        status="error",
        error=str(error),
        pending_action=pending_action,
        pending_count=pending_count,
        retrain_requested=False,
        model_version=bundle.ticker + ":" + bundle.interval + ":" + bundle.trained_at if bundle else None,
    )

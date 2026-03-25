"""Shared dataclasses used by the monitor worker, storage, and dashboard."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from monitor.config import normalize_asset_type, normalize_interval, utc_now_iso


def _json_default(value: Any) -> Any:
    if hasattr(value, "__float__"):
        return float(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


@dataclass
class WatchlistItem:
    """A single ticker entry in the persisted watchlist."""

    ticker: str
    asset_type: str = "stock"
    interval: str = "15m"
    enabled: bool = True
    sentiment_enabled: bool = True
    retrain_minutes: int | None = None
    infer_minutes: int | None = None
    notes: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def normalized(self) -> "WatchlistItem":
        self.ticker = self.ticker.strip().upper()
        self.asset_type = normalize_asset_type(self.asset_type, self.ticker)
        self.interval = normalize_interval(self.interval)
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "WatchlistItem":
        return cls(**payload).normalized()


@dataclass
class MonitorWatchlistConfig:
    """Top-level persisted watchlist settings."""

    version: int = 1
    updated_at: str = field(default_factory=utc_now_iso)
    sentiment_enabled: bool = True
    items: list[WatchlistItem] = field(default_factory=list)

    def normalized(self) -> "MonitorWatchlistConfig":
        self.items = [item.normalized() for item in self.items]
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "updated_at": self.updated_at,
            "sentiment_enabled": self.sentiment_enabled,
            "items": [item.to_dict() for item in self.items],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "MonitorWatchlistConfig":
        if not payload:
            return cls()
        raw_items = payload.get("items")
        if raw_items is None:
            raw_items = payload.get("watchlist", [])
        settings = payload.get("settings") if isinstance(payload.get("settings"), dict) else {}
        sentiment_enabled = payload.get("sentiment_enabled")
        if sentiment_enabled is None:
            sentiment_enabled = settings.get("sentiment_enabled", True)
        items = [WatchlistItem.from_dict(item) for item in raw_items]
        return cls(
            version=int(payload.get("version", 1)),
            updated_at=payload.get("updated_at", utc_now_iso()),
            sentiment_enabled=bool(sentiment_enabled),
            items=items,
        ).normalized()


@dataclass
class SentimentSnapshot:
    """Normalized sentiment payload returned by a provider."""

    score: float = 0.0
    status: str = "news unavailable"
    source: str | None = None
    summary: str | None = None
    headline_count: int | None = None
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def available(self) -> bool:
        return self.status.lower() not in {"news unavailable", "unavailable", "none"}


@dataclass
class MonitorEvent:
    """Append-only event record stored in monitor history."""

    timestamp: str
    ticker: str
    event_type: str
    message: str
    payload: dict[str, Any] = field(default_factory=dict)
    level: str = "info"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TickerState:
    """Current advisory state for one monitored ticker."""

    ticker: str
    asset_type: str
    interval: str
    enabled: bool = True
    action: str = "HOLD"
    stance: str = "NEUTRAL"
    confidence: float = 0.0
    reasons: list[str] = field(default_factory=list)
    components: dict[str, Any] = field(default_factory=dict)
    sentiment_score: float = 0.0
    sentiment_status: str = "news unavailable"
    freshness_seconds: float | None = None
    model_age_minutes: float | None = None
    last_bar_time: str | None = None
    last_observation_time: str | None = None
    last_update_time: str | None = None
    trained_at: str | None = None
    next_infer_at: str | None = None
    next_retrain_at: str | None = None
    status: str = "idle"
    error: str | None = None
    pending_action: str | None = None
    pending_count: int = 0
    retrain_requested: bool = False
    model_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TickerState":
        return cls(**payload)


@dataclass
class MonitorState:
    """Serializable runtime snapshot for the dashboard."""

    generated_at: str = field(default_factory=utc_now_iso)
    watchlist_version: int = 1
    tickers: dict[str, TickerState] = field(default_factory=dict)
    events: list[MonitorEvent] = field(default_factory=list)
    notes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "watchlist_version": self.watchlist_version,
            "tickers": {ticker: state.to_dict() for ticker, state in self.tickers.items()},
            "events": [event.to_dict() for event in self.events],
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "MonitorState":
        if not payload:
            return cls()
        tickers = {
            ticker: TickerState.from_dict(state)
            for ticker, state in payload.get("tickers", {}).items()
        }
        events = [
            MonitorEvent(**event)
            for event in payload.get("events", [])
        ]
        return cls(
            generated_at=payload.get("generated_at", utc_now_iso()),
            watchlist_version=int(payload.get("watchlist_version", 1)),
            tickers=tickers,
            events=events,
            notes=dict(payload.get("notes", {})),
        )

    def latest_tickers(self) -> list[TickerState]:
        return list(self.tickers.values())


# Backward-compatible alias used by the service/storage layer.
MonitorSnapshot = MonitorState

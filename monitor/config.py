"""Monitor-specific configuration and scheduling defaults."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

SUPPORTED_INTERVALS: tuple[str, ...] = ("5m", "15m", "1h")
SUPPORTED_ASSET_TYPES: tuple[str, ...] = ("stock", "crypto")


@dataclass(frozen=True)
class RefreshPolicy:
    """Polling and retraining cadence for a given intraday interval."""

    infer_minutes: int
    retrain_minutes: int
    buffer_seconds: int = 15


DEFAULT_REFRESH_POLICIES: dict[str, RefreshPolicy] = {
    "5m": RefreshPolicy(infer_minutes=5, retrain_minutes=60, buffer_seconds=15),
    "15m": RefreshPolicy(infer_minutes=15, retrain_minutes=120, buffer_seconds=15),
    "1h": RefreshPolicy(infer_minutes=60, retrain_minutes=240, buffer_seconds=15),
}


@dataclass
class MonitorSettings:
    """Runtime paths and polling defaults for the local monitor."""

    output_dir: str = "output"
    state_filename: str = "monitor_state.json"
    config_filename: str = "monitor_config.json"
    history_filename: str = "monitor_history.jsonl.gz"
    actions_filename: str = "monitor_commands.jsonl"
    history_meta_filename: str = "monitor_history.meta.json"
    model_dirname: str = "monitor_models"
    poll_interval_seconds: int = 15
    default_watchlist: list[dict] = field(default_factory=list)


def normalize_interval(interval: str) -> str:
    """Map caller input to one of the curated monitor intervals."""

    normalized = (interval or "").strip().lower()
    if normalized == "60m":
        normalized = "1h"
    if normalized not in SUPPORTED_INTERVALS:
        raise ValueError(
            f"Unsupported monitor interval '{interval}'. "
            f"Supported values: {', '.join(SUPPORTED_INTERVALS)}."
        )
    return normalized


def normalize_asset_type(asset_type: str | None, ticker: str | None = None) -> str:
    """Normalize an asset type, with a conservative ticker-based fallback."""

    if asset_type:
        normalized = asset_type.strip().lower()
        if normalized in SUPPORTED_ASSET_TYPES:
            return normalized
    if ticker and ticker.upper().endswith("-USD"):
        return "crypto"
    return "stock"


def refresh_policy_for_interval(interval: str) -> RefreshPolicy:
    """Return the default refresh policy for a supported interval."""

    normalized = normalize_interval(interval)
    return DEFAULT_REFRESH_POLICIES[normalized]


def infer_lookback_days(interval: str, asset_type: str | None = None) -> int:
    """Choose a conservative history window for retraining and inference."""

    normalized = normalize_interval(interval)
    asset = normalize_asset_type(asset_type)
    if normalized in {"5m", "15m"}:
        return 60
    if normalized == "1h":
        return 730 if asset == "crypto" else 365
    return 60


def utc_now_iso() -> str:
    """UTC timestamp helper used by several monitor modules."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

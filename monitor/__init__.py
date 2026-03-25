"""Intraday advisory monitor package.

This package provides the core building blocks for a local, single-user
intraday monitor:

* watchlist configuration and persistence
* monitor state and event history
* intraday feature engineering
* hybrid scoring and anti-flapping rules
* model training and inference helpers
* a worker/service facade that can be run in-process or as a subprocess

The package is intentionally self-contained so ``main.py`` and the Flask
dashboard can adopt it later without entangling the existing batch pipeline.
"""

from monitor.config import (
    DEFAULT_REFRESH_POLICIES,
    MonitorSettings,
    RefreshPolicy,
    SUPPORTED_ASSET_TYPES,
    SUPPORTED_INTERVALS,
    infer_lookback_days,
    normalize_asset_type,
    normalize_interval,
    refresh_policy_for_interval,
)
from monitor.data import fetch_monitor_ohlcv
from monitor.features import build_monitor_feature_frame, monitor_feature_columns
from monitor.modeling import (
    IntradayModelBundle,
    load_monitor_bundle,
    save_monitor_bundle,
    train_intraday_bundle,
)
from monitor.scoring import apply_anti_flap, score_intraday_bundle
from monitor.sentiment import (
    NeutralSentimentProvider,
    SentimentProvider,
    StaticSentimentProvider,
)
from monitor.service import MonitorService, create_monitor_process, run_monitor_worker
from monitor.storage import MonitorStorage
from monitor.types import (
    MonitorEvent,
    MonitorSnapshot,
    MonitorState,
    MonitorWatchlistConfig,
    SentimentSnapshot,
    TickerState,
    WatchlistItem,
)
from monitor.worker import MonitorWorker, should_monitor_ticker

__all__ = [
    "DEFAULT_REFRESH_POLICIES",
    "MonitorEvent",
    "MonitorSettings",
    "MonitorService",
    "MonitorSnapshot",
    "MonitorState",
    "MonitorStorage",
    "MonitorWatchlistConfig",
    "MonitorWorker",
    "NeutralSentimentProvider",
    "RefreshPolicy",
    "SentimentProvider",
    "SentimentSnapshot",
    "StaticSentimentProvider",
    "SUPPORTED_ASSET_TYPES",
    "SUPPORTED_INTERVALS",
    "TickerState",
    "WatchlistItem",
    "apply_anti_flap",
    "build_monitor_feature_frame",
    "create_monitor_process",
    "fetch_monitor_ohlcv",
    "infer_lookback_days",
    "load_monitor_bundle",
    "monitor_feature_columns",
    "normalize_asset_type",
    "normalize_interval",
    "refresh_policy_for_interval",
    "run_monitor_worker",
    "save_monitor_bundle",
    "score_intraday_bundle",
    "should_monitor_ticker",
    "train_intraday_bundle",
]

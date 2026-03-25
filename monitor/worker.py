"""Background monitor worker and orchestration logic."""

from __future__ import annotations

import os
import threading
import time
import traceback
from datetime import datetime, timedelta
from typing import Callable, Iterable, Sequence

import pandas as pd

from monitor.config import MonitorSettings, infer_lookback_days, normalize_asset_type, normalize_interval, refresh_policy_for_interval, utc_now_iso
from monitor.data import fetch_monitor_ohlcv
from monitor.modeling import IntradayModelBundle, load_monitor_bundle, save_monitor_bundle, train_intraday_bundle
from monitor.scoring import make_failure_state, score_intraday_bundle
from monitor.sentiment import NeutralSentimentProvider, SentimentProvider
from monitor.storage import MonitorStorage
from monitor.types import MonitorEvent, MonitorSnapshot, MonitorState, MonitorWatchlistConfig, TickerState, WatchlistItem


def should_monitor_ticker(
    *,
    asset_type: str,
    timestamp: datetime | pd.Timestamp | None = None,
) -> bool:
    """Return whether the advisory monitor should run for an asset right now."""

    now = pd.Timestamp(timestamp or datetime.utcnow())
    if normalize_asset_type(asset_type) == "crypto":
        return True
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    ny_time = now.tz_convert("America/New_York")
    if ny_time.weekday() >= 5:
        return False
    market_open = ny_time.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close = ny_time.replace(hour=16, minute=0, second=0, microsecond=0)
    return market_open <= ny_time <= market_close


class MonitorWorker:
    """Local, single-user worker that polls the watchlist and updates state."""

    def __init__(
        self,
        storage: MonitorStorage | None = None,
        *,
        data_fetcher: Callable[..., pd.DataFrame] = fetch_monitor_ohlcv,
        sentiment_provider: SentimentProvider | None = None,
        settings: MonitorSettings | None = None,
        model_dir: str | None = None,
        seq_length: int = 60,
    ) -> None:
        self.storage = storage or MonitorStorage(settings=settings)
        self.settings = self.storage.settings
        self.data_fetcher = data_fetcher
        self.sentiment_provider = sentiment_provider or NeutralSentimentProvider()
        self.seq_length = seq_length
        self.model_dir = model_dir or self.storage.model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        self._stop_event = threading.Event()

    def _bundle_path(self, ticker: str, interval: str) -> str:
        safe_ticker = ticker.replace("/", "_")
        return os.path.join(self.model_dir, f"{safe_ticker}_{interval}.pkl")

    def _load_bundle(self, ticker: str, interval: str) -> IntradayModelBundle | None:
        path = self._bundle_path(ticker, interval)
        if not os.path.exists(path):
            return None
        try:
            return load_monitor_bundle(path)
        except Exception:
            return None

    def _save_bundle(self, bundle: IntradayModelBundle) -> str:
        return save_monitor_bundle(bundle, self._bundle_path(bundle.ticker, bundle.interval))

    def _policy_due(self, state: TickerState | None, policy_minutes: int, now: datetime) -> bool:
        if state is None or not state.last_update_time:
            return True
        try:
            last_update = pd.Timestamp(state.last_update_time).to_pydatetime()
            return now - last_update >= timedelta(minutes=policy_minutes)
        except Exception:
            return True

    def _should_market_run(self, item: WatchlistItem, now: datetime) -> bool:
        return should_monitor_ticker(asset_type=item.asset_type, timestamp=pd.Timestamp(now, tz="UTC"))

    def _list_enabled_items(self, config: MonitorWatchlistConfig) -> list[WatchlistItem]:
        return [item.normalized() for item in config.items if item.enabled]

    def _train_or_load_bundle(self, item: WatchlistItem, raw_df: pd.DataFrame, force_retrain: bool = False) -> IntradayModelBundle:
        path = self._bundle_path(item.ticker, item.interval)
        bundle = None if force_retrain else self._load_bundle(item.ticker, item.interval)
        if bundle is not None:
            return bundle
        bundle = train_intraday_bundle(
            raw_df,
            ticker=item.ticker,
            asset_type=item.asset_type,
            interval=item.interval,
            seq_length=self.seq_length,
        )
        self._save_bundle(bundle)
        return bundle

    def _append_event(self, ticker: str, event_type: str, message: str, *, level: str = "info", payload: dict | None = None) -> MonitorEvent:
        event = MonitorEvent(
            timestamp=utc_now_iso(),
            ticker=ticker,
            event_type=event_type,
            message=message,
            payload=payload or {},
            level=level,
        )
        self.storage.append_history_record(event)
        return event

    def run_once(self, *, force_tickers: Sequence[str] | None = None) -> MonitorState:
        """Poll the configured watchlist once and update persisted state."""

        now = datetime.utcnow()
        queued_retrains, refresh_requested = self.consume_retrain_requests()
        force_set = {symbol.upper() for symbol in force_tickers or []}
        force_set.update(symbol.upper() for symbol in queued_retrains if symbol != "*")
        config = self.storage.load_watchlist_config().normalized()
        state = self.storage.load_state()
        state.watchlist_version = config.version
        state.events = []
        if "*" in queued_retrains:
            force_set.update(item.ticker.upper() for item in self._list_enabled_items(config))
        if refresh_requested:
            force_set.update(item.ticker.upper() for item in self._list_enabled_items(config))

        for item in self._list_enabled_items(config):
            ticker = item.ticker.upper()
            previous_state = state.tickers.get(ticker)
            if not self._should_market_run(item, now):
                stale_state = previous_state or TickerState(
                    ticker=ticker,
                    asset_type=item.asset_type,
                    interval=item.interval,
                )
                stale_state.status = "closed"
                stale_state.last_update_time = utc_now_iso()
                stale_state.reasons = ["market closed"]
                stale_state.action = stale_state.action or "HOLD"
                stale_state.stance = stale_state.stance or "NEUTRAL"
                state.tickers[ticker] = stale_state
                event = self._append_event(ticker, "market_closed", "Market is closed for this ticker.", payload={"interval": item.interval, "asset_type": item.asset_type})
                state.events.append(event)
                continue

            policy = refresh_policy_for_interval(item.interval)
            should_retrain = item.ticker in force_set
            if previous_state and previous_state.trained_at:
                try:
                    trained_at = pd.Timestamp(previous_state.trained_at).to_pydatetime()
                    should_retrain = should_retrain or (now - trained_at) >= timedelta(minutes=policy.retrain_minutes)
                except Exception:
                    should_retrain = True
            else:
                should_retrain = True

            try:
                raw_df = self.data_fetcher(
                    ticker,
                    item.interval,
                    asset_type=item.asset_type,
                    lookback_days=infer_lookback_days(item.interval, item.asset_type),
                )
                if raw_df.empty:
                    raise ValueError("empty history returned")
                bundle = self._train_or_load_bundle(item, raw_df, force_retrain=should_retrain)
                scored_state = score_intraday_bundle(
                    bundle,
                    raw_df,
                    previous_state=previous_state,
                    sentiment_provider=self.sentiment_provider,
                    current_time=now,
                    sentiment_enabled=config.sentiment_enabled and item.sentiment_enabled,
                )
                if should_retrain:
                    scored_state.retrain_requested = False
                    scored_state.status = "ok"
                    self._append_event(
                        ticker,
                        "retrained",
                        "Model bundle retrained.",
                        payload={"training_summary": bundle.training_summary},
                    )
                if previous_state and previous_state.action != scored_state.action:
                    self._append_event(
                        ticker,
                        "signal_change",
                        f"{previous_state.action} -> {scored_state.action}",
                        payload={
                            "previous_action": previous_state.action,
                            "new_action": scored_state.action,
                            "confidence": scored_state.confidence,
                        },
                    )
                state.tickers[ticker] = scored_state
                state.events.append(
                    MonitorEvent(
                        timestamp=utc_now_iso(),
                        ticker=ticker,
                        event_type="update",
                        message="Monitor tick completed.",
                        payload=scored_state.to_dict(),
                    )
                )
            except Exception as exc:
                traceback.print_exc()
                bundle = self._load_bundle(ticker, item.interval)
                failure_state = make_failure_state(
                    bundle,
                    ticker,
                    item.asset_type,
                    item.interval,
                    error=exc,
                    previous_state=previous_state,
                    current_time=now,
                )
                state.tickers[ticker] = failure_state
                event = self._append_event(
                    ticker,
                    "error",
                    "Monitor tick failed.",
                    level="error",
                    payload={"error": str(exc)},
                )
                state.events.append(event)

        state.notes = {
            "watchlist_size": len(config.items),
            "enabled_items": len(self._list_enabled_items(config)),
            "updated_at": utc_now_iso(),
        }
        self.storage.save_state(state)
        return state

    def run_forever(self, *, poll_interval_seconds: int | None = None) -> None:
        """Continuously poll until stopped."""

        poll_interval_seconds = poll_interval_seconds or self.settings.poll_interval_seconds
        while not self._stop_event.is_set():
            self.run_once()
            self._stop_event.wait(poll_interval_seconds)

    def stop(self) -> None:
        self._stop_event.set()

    def load_state(self) -> MonitorState:
        return self.storage.load_state()

    def load_watchlist(self) -> MonitorWatchlistConfig:
        return self.storage.load_watchlist_config()

    def save_watchlist(self, config: MonitorWatchlistConfig) -> MonitorWatchlistConfig:
        return self.storage.save_watchlist_config(config.normalized())

    def set_watchlist(self, items: Iterable[WatchlistItem]) -> MonitorWatchlistConfig:
        config = MonitorWatchlistConfig(items=[item.normalized() for item in items])
        return self.save_watchlist(config)

    def request_retrain(self, ticker: str) -> dict[str, object]:
        return self.storage.request_retrain(ticker)

    def consume_retrain_requests(self) -> tuple[list[str], bool]:
        return self.storage.consume_retrain_requests()

    def get_history(self, *, limit: int | None = None, ticker: str | None = None) -> list[dict[str, object]]:
        return self.storage.read_history(limit=limit, ticker=ticker)

    def bundle_path(self, ticker: str, interval: str) -> str:
        return self._bundle_path(ticker.upper(), normalize_interval(interval))

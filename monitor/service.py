"""Service façade for starting and coordinating the monitor worker."""

from __future__ import annotations

import multiprocessing as mp
from typing import Iterable, Sequence

from hardware import seed_everything
from monitor.config import MonitorSettings
from monitor.data import fetch_monitor_ohlcv
from monitor.sentiment import NeutralSentimentProvider, SentimentProvider
from monitor.storage import MonitorStorage
from monitor.types import MonitorState, MonitorWatchlistConfig, WatchlistItem
from monitor.worker import MonitorWorker


class MonitorService:
    """Thin API for future CLI/dashboard integration."""

    def __init__(
        self,
        *,
        settings: MonitorSettings | None = None,
        storage: MonitorStorage | None = None,
        data_fetcher=None,
        sentiment_provider: SentimentProvider | None = None,
        seq_length: int = 60,
    ) -> None:
        self.settings = settings or MonitorSettings()
        self.storage = storage or MonitorStorage(settings=self.settings)
        self.worker = MonitorWorker(
            storage=self.storage,
            data_fetcher=data_fetcher if data_fetcher is not None else fetch_monitor_ohlcv,
            sentiment_provider=sentiment_provider or NeutralSentimentProvider(),
            settings=self.settings,
            seq_length=seq_length,
        )

    def get_state(self) -> MonitorState:
        return self.worker.load_state()

    def get_watchlist(self) -> MonitorWatchlistConfig:
        return self.worker.load_watchlist()

    def set_watchlist(self, items: Iterable[WatchlistItem]) -> MonitorWatchlistConfig:
        return self.worker.set_watchlist(items)

    def request_retrain(self, ticker: str) -> dict[str, object]:
        return self.worker.request_retrain(ticker)

    def get_history(self, *, limit: int | None = None, ticker: str | None = None) -> list[dict[str, object]]:
        return self.worker.get_history(limit=limit, ticker=ticker)

    def run_once(self, *, force_tickers: Sequence[str] | None = None) -> MonitorState:
        return self.worker.run_once(force_tickers=force_tickers)

    def run_forever(self, *, poll_interval_seconds: int | None = None) -> None:
        self.worker.run_forever(poll_interval_seconds=poll_interval_seconds)

    def start_process(self, *, poll_interval_seconds: int | None = None) -> mp.Process:
        """Launch the worker in a separate local subprocess."""

        process = mp.Process(
            target=run_monitor_worker,
            kwargs={
                "settings": self.settings,
                "poll_interval_seconds": poll_interval_seconds,
            },
            daemon=True,
        )
        process.start()
        return process


def run_monitor_worker(
    *,
    settings: MonitorSettings | None = None,
    poll_interval_seconds: int | None = None,
) -> None:
    """Process entrypoint used by ``MonitorService.start_process``."""

    seed_everything()
    service = MonitorService(settings=settings)
    service.run_forever(poll_interval_seconds=poll_interval_seconds)


def create_monitor_process(
    *,
    settings: MonitorSettings | None = None,
    poll_interval_seconds: int | None = None,
) -> mp.Process:
    """Convenience wrapper for code that wants a standalone process handle."""

    process = mp.Process(
        target=run_monitor_worker,
        kwargs={
            "settings": settings,
            "poll_interval_seconds": poll_interval_seconds,
        },
        daemon=True,
    )
    return process

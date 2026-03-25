"""Optional sentiment provider hook used by the monitor ensemble."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from monitor.types import SentimentSnapshot


class SentimentProvider(Protocol):
    """Provider contract for normalized sentiment scores in [-1, 1]."""

    def fetch(
        self,
        ticker: str,
        *,
        interval: str,
        asset_type: str,
        as_of: Any | None = None,
        context: dict[str, Any] | None = None,
    ) -> SentimentSnapshot:
        raise NotImplementedError


@dataclass
class NeutralSentimentProvider:
    """Default provider used when no news/sentiment source is configured."""

    status: str = "news unavailable"

    def fetch(
        self,
        ticker: str,
        *,
        interval: str,
        asset_type: str,
        as_of: Any | None = None,
        context: dict[str, Any] | None = None,
    ) -> SentimentSnapshot:
        return SentimentSnapshot(score=0.0, status=self.status, source=None, summary=None)


@dataclass
class StaticSentimentProvider:
    """Simple deterministic provider that returns a fixed score.

    Useful for tests and for plugging in a basic manual sentiment signal.
    """

    score: float = 0.0
    status: str = "configured"
    source: str = "static"
    summary: str | None = None

    def fetch(
        self,
        ticker: str,
        *,
        interval: str,
        asset_type: str,
        as_of: Any | None = None,
        context: dict[str, Any] | None = None,
    ) -> SentimentSnapshot:
        bounded = max(-1.0, min(1.0, float(self.score)))
        return SentimentSnapshot(
            score=bounded,
            status=self.status,
            source=self.source,
            summary=self.summary,
        )

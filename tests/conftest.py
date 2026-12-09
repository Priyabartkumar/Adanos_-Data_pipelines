"""Shared fixtures. No test here needs Postgres, Redis or a model download."""

from __future__ import annotations

import os
from datetime import UTC, datetime

import pytest

# Set before any adanos import so the settings singleton picks them up.
os.environ.setdefault("ADANOS_LOG_LEVEL", "CRITICAL")
# Transformers are exercised in their own test, which skips when unavailable.
os.environ.setdefault("ADANOS_SENTIMENT__ENABLE_TRANSFORMERS", "false")

from adanos.resolution.universe import TickerEntry, TickerUniverse  # noqa: E402
from adanos.schemas import DocKind, Engagement, RawDocument, Source  # noqa: E402


@pytest.fixture(scope="session")
def universe() -> TickerUniverse:
    """A small universe with the awkward cases: ambiguous names and collisions."""
    return TickerUniverse(
        [
            TickerEntry("AAPL", "Apple", aliases=["Apple Inc"], is_ambiguous=True,
                        context_terms=["iphone", "tim cook", "app store"]),
            TickerEntry("NVDA", "Nvidia", context_terms=["gpu", "jensen huang", "data center"]),
            TickerEntry("TSLA", "Tesla", is_ambiguous=True,
                        context_terms=["elon musk", "cybertruck"]),
            TickerEntry("AMZN", "Amazon", is_ambiguous=True, context_terms=["aws", "prime"]),
            TickerEntry("V", "Visa", is_ambiguous=True, context_terms=["card volume"]),
            TickerEntry("GME", "GameStop", context_terms=["ryan cohen"]),
            TickerEntry("BYND", "Beyond Meat", context_terms=["plant based"]),
            TickerEntry("ZM", "Zoom", is_ambiguous=True, context_terms=["enterprise seats"]),
            TickerEntry("IT", "Gartner"),  # symbol that is also a common word
        ]
    )


@pytest.fixture
def make_doc():
    """Factory for RawDocuments with sensible defaults."""

    def _make(
        text: str,
        source: str = "reddit",
        kind: str = "submission",
        channel: str | None = "wallstreetbets",
        created_at: datetime | None = None,
        **kwargs,
    ) -> RawDocument:
        return RawDocument(
            source=Source(source),
            kind=DocKind(kind),
            source_id=kwargs.pop("source_id", "test-1"),
            text=text,
            title=kwargs.pop("title", text if kind == "headline" else None),
            created_at=created_at or datetime.now(UTC),
            channel=channel,
            engagement=kwargs.pop("engagement", Engagement()),
            **kwargs,
        )

    return _make

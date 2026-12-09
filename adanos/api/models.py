"""Response shapes for the API.

Separate from the internal `schemas.py` on purpose: the wire format is a contract
with consumers and should not change just because an internal field is renamed.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from adanos.schemas import SignalPoint


class SentimentResponse(BaseModel):
    """The signal for one ticker. The endpoint this whole pipeline exists for."""

    ticker: str
    # -1 bearish .. +1 bullish, weighted by source credibility and engagement.
    sentiment: float = Field(ge=-1.0, le=1.0)
    label: str = Field(description="bullish | bearish | neutral")
    # Unweighted mean, so a caller can see how much the weighting moved things.
    raw_sentiment: float
    mentions: int
    window: str
    as_of: datetime

    bullish: int = 0
    bearish: int = 0
    neutral: int = 0

    by_source: dict[str, float] = Field(default_factory=dict)
    mentions_by_source: dict[str, int] = Field(default_factory=dict)

    # 0..1. High means one source is carrying the signal, so treat it carefully.
    concentration: float = 0.0
    # False when mention count is under the configured floor: the number is
    # returned anyway, but flagged as thin rather than silently trusted.
    confident: bool = True

    @classmethod
    def from_signal(
        cls,
        point: SignalPoint,
        *,
        neutral_band: float,
        min_mentions: int,
    ) -> SentimentResponse:
        if point.sentiment > neutral_band:
            label = "bullish"
        elif point.sentiment < -neutral_band:
            label = "bearish"
        else:
            label = "neutral"

        return cls(
            ticker=point.ticker,
            sentiment=round(point.sentiment, 4),
            label=label,
            raw_sentiment=round(point.raw_sentiment, 4),
            mentions=point.mentions,
            window=point.bucket,
            as_of=point.bucket_start,
            bullish=point.bullish,
            bearish=point.bearish,
            neutral=point.neutral,
            by_source={k: round(v, 4) for k, v in point.by_source.items()},
            mentions_by_source=point.mentions_by_source,
            concentration=round(point.concentration, 4),
            confident=point.mentions >= min_mentions,
        )

    @classmethod
    def empty(cls, ticker: str, window: str, as_of: datetime) -> SentimentResponse:
        """No mentions in the window. Not an error: an absence of signal."""
        return cls(
            ticker=ticker.upper(),
            sentiment=0.0,
            label="neutral",
            raw_sentiment=0.0,
            mentions=0,
            window=window,
            as_of=as_of,
            confident=False,
        )


class HistoryPoint(BaseModel):
    bucket_start: datetime
    sentiment: float
    raw_sentiment: float
    mentions: int
    bullish: int = 0
    bearish: int = 0
    neutral: int = 0


class HistoryResponse(BaseModel):
    ticker: str
    bucket: str
    points: list[HistoryPoint]


class BatchSentimentResponse(BaseModel):
    """Several tickers in one round trip, for watchlists and dashboards."""

    window: str
    as_of: datetime
    signals: dict[str, SentimentResponse]
    missing: list[str] = Field(
        default_factory=list, description="Requested tickers with no mentions in the window."
    )


class MoverItem(BaseModel):
    ticker: str
    sentiment: float
    mentions: int
    label: str


class MoversResponse(BaseModel):
    window: str
    direction: str
    as_of: datetime
    movers: list[MoverItem]


class MentionItem(BaseModel):
    """A single scored mention, for drilling into why a signal moved."""

    # `model_name` names the scoring model; clear pydantic's reserved prefix.
    model_config = ConfigDict(protected_namespaces=())

    source: str
    kind: str
    created_at: datetime
    sentiment: float
    label: str
    model_name: str
    match_method: str
    match_confidence: float
    weight: float
    channel: str | None = None
    author: str | None = None
    url: str | None = None
    excerpt: str | None = None


class MentionsResponse(BaseModel):
    ticker: str
    window: str
    total: int
    mentions: list[MentionItem]


class TickerInfo(BaseModel):
    ticker: str
    name: str
    exchange: str | None = None
    sector: str | None = None
    aliases: list[str] = Field(default_factory=list)
    is_ambiguous: bool = False


class HealthResponse(BaseModel):
    status: str
    database: bool
    cache: bool
    queue_depth: int | None = None
    queue_lag: int | None = None
    version: str


class StatsResponse(BaseModel):
    tickers: int
    mentions_last_hour: int
    mentions_last_day: int
    documents_last_hour: int
    by_source_last_hour: dict[str, int]
    cache: dict[str, object]

"""The contracts that move between stages.

    collector -> RawDocument -> queue -> resolver -> TickerMatch
              -> scorer -> ScoredMention -> storage -> SignalPoint -> API

Every stage speaks these types only, so a source can be added or a model swapped
without touching the stages on either side.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Source(StrEnum):
    REDDIT = "reddit"
    X = "x"
    NEWS = "news"
    POLYMARKET = "polymarket"


class DocKind(StrEnum):
    """What the document is, within its source."""

    SUBMISSION = "submission"
    COMMENT = "comment"
    TWEET = "tweet"
    HEADLINE = "headline"
    MARKET = "market"


class MatchMethod(StrEnum):
    """How a ticker was found in the text."""

    CASHTAG = "cashtag"
    COMPANY_NAME = "company_name"
    BARE_TICKER = "bare_ticker"
    MARKET_METADATA = "market_metadata"


class Engagement(BaseModel):
    """Normalised engagement across sources; absent fields stay None."""

    model_config = ConfigDict(extra="ignore")

    score: int | None = None          # reddit upvotes, X likes
    comments: int | None = None       # reddit replies, X replies
    shares: int | None = None         # X retweets
    views: int | None = None
    followers: int | None = None      # author reach, X
    volume_usd: float | None = None   # polymarket traded volume

    def magnitude(self) -> float:
        """A single non-negative number standing in for reach."""
        parts = [
            self.score or 0,
            (self.comments or 0) * 2,
            (self.shares or 0) * 3,
            (self.views or 0) / 100.0,
            (self.followers or 0) / 1000.0,
            (self.volume_usd or 0.0) / 1000.0,
        ]
        return max(0.0, float(sum(parts)))


class RawDocument(BaseModel):
    """One unit of text pulled from a source, before any interpretation."""

    model_config = ConfigDict(extra="ignore")

    source: Source
    kind: DocKind
    # Stable id from the source itself (reddit fullname, tweet id, article url hash).
    source_id: str
    text: str
    title: str | None = None
    url: str | None = None
    author: str | None = None
    lang: str | None = None
    # When the content was created at the source, not when we fetched it.
    created_at: datetime
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    channel: str | None = Field(None, description="Subreddit, feed name, or market slug.")
    engagement: Engagement = Field(default_factory=Engagement)
    # Source-specific extras the resolver or scorer may use (e.g. market outcome prices).
    meta: dict[str, Any] = Field(default_factory=dict)

    @field_validator("created_at", "fetched_at")
    @classmethod
    def _tz_aware(cls, v: datetime) -> datetime:
        return v.replace(tzinfo=UTC) if v.tzinfo is None else v.astimezone(UTC)

    @property
    def dedupe_key(self) -> str:
        return f"{self.source.value}:{self.source_id}"

    def full_text(self) -> str:
        """Title and body together; what the matcher and scorer read."""
        if self.title and self.title.strip() and self.title.strip() != self.text.strip():
            return f"{self.title.strip()}\n\n{self.text.strip()}"
        return self.text.strip()

    def content_hash(self) -> str:
        """Hash of the text, to catch the same article syndicated under many URLs."""
        norm = " ".join(self.full_text().lower().split())
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:32]


class TickerMatch(BaseModel):
    """A ticker found in a document, with the evidence that justified it."""

    ticker: str
    name: str | None = None
    method: MatchMethod
    # Where in the text the match was found, for auditing.
    span_start: int
    span_end: int
    matched_text: str
    # 0..1 confidence after the context check.
    confidence: float = Field(ge=0.0, le=1.0)
    context_score: float = 0.0
    context_keywords: list[str] = Field(default_factory=list)
    # Set when the match was rejected; kept for observability, not stored as a mention.
    rejected: bool = False
    reject_reason: str | None = None


class SentimentScore(BaseModel):
    """Output of one model, or of the ensemble."""

    # `model_name` is a deliberate field name; clear pydantic's reserved prefix.
    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    # -1 (bearish) .. +1 (bullish)
    compound: float = Field(ge=-1.0, le=1.0)
    positive: float = 0.0
    negative: float = 0.0
    neutral: float = 0.0
    label: str = "neutral"
    model_name: str = "unknown"
    # Set on the ensemble result: the per-model components that produced it.
    components: dict[str, float] = Field(default_factory=dict)


class ScoredMention(BaseModel):
    """A document, a ticker it mentions, and the sentiment of that mention.

    This is the atomic row the aggregator rolls up and the API ultimately serves.
    """

    source: Source
    kind: DocKind
    source_id: str
    ticker: str
    created_at: datetime
    text: str
    url: str | None = None
    author: str | None = None
    channel: str | None = None

    match_method: MatchMethod
    match_confidence: float
    context_score: float = 0.0

    sentiment: SentimentScore
    engagement: Engagement = Field(default_factory=Engagement)
    # The aggregation weight computed at write time, so rollups stay a pure sum.
    weight: float = 1.0
    content_hash: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class SignalPoint(BaseModel):
    """One aggregated sentiment reading for one ticker over one bucket."""

    ticker: str
    bucket_start: datetime
    bucket: str
    sentiment: float = Field(ge=-1.0, le=1.0, description="Weighted mean compound.")
    raw_sentiment: float = Field(0.0, description="Unweighted mean, for comparison.")
    mentions: int = 0
    weight_sum: float = 0.0
    bullish: int = 0
    bearish: int = 0
    neutral: int = 0
    by_source: dict[str, float] = Field(default_factory=dict)
    mentions_by_source: dict[str, int] = Field(default_factory=dict)
    # Share of total weight from the single heaviest source; high == one-sided signal.
    concentration: float = 0.0

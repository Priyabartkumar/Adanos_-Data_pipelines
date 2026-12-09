"""End-to-end through stages 2 and 3, plus the contracts that join the stages.

No Postgres or Redis: the worker's resolve-and-score path is exercised directly,
which is where the stage boundaries are most likely to drift.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from adanos.aggregation.weights import MentionWeigher
from adanos.config import AggregationConfig, ResolutionConfig, SentimentConfig
from adanos.resolution.resolver import TickerResolver
from adanos.schemas import (
    DocKind,
    Engagement,
    MatchMethod,
    RawDocument,
    ScoredMention,
    Source,
)
from adanos.sentiment.engine import SentimentEngine


# ------------------------------------------------------------------- contracts


def test_full_text_joins_title_and_body() -> None:
    doc = RawDocument(
        source=Source.REDDIT,
        kind=DocKind.SUBMISSION,
        source_id="t3_a",
        title="NVDA earnings",
        text="buying calls",
        created_at=datetime.now(UTC),
    )
    assert doc.full_text() == "NVDA earnings\n\nbuying calls"


def test_full_text_does_not_duplicate_a_link_post_title() -> None:
    """Link posts carry their text in the title; it must not appear twice."""
    doc = RawDocument(
        source=Source.REDDIT,
        kind=DocKind.SUBMISSION,
        source_id="t3_a",
        title="NVDA earnings",
        text="NVDA earnings",
        created_at=datetime.now(UTC),
    )
    assert doc.full_text() == "NVDA earnings"


def test_naive_timestamps_are_coerced_to_utc() -> None:
    doc = RawDocument(
        source=Source.X,
        kind=DocKind.TWEET,
        source_id="1",
        text="x",
        created_at=datetime(2026, 1, 1, 12, 0, 0),  # noqa: DTZ001 - the point of the test
    )
    assert doc.created_at.tzinfo is UTC


def test_content_hash_ignores_whitespace_and_case() -> None:
    """The same article syndicated under many URLs must hash alike."""

    def mk(text: str) -> RawDocument:
        return RawDocument(
            source=Source.NEWS,
            kind=DocKind.HEADLINE,
            source_id="a",
            text=text,
            created_at=datetime.now(UTC),
        )

    assert mk("Apple Beats Estimates").content_hash() == mk("apple   beats estimates").content_hash()


def test_content_hash_differs_for_different_text() -> None:
    def mk(text: str) -> RawDocument:
        return RawDocument(
            source=Source.NEWS, kind=DocKind.HEADLINE, source_id="a", text=text,
            created_at=datetime.now(UTC),
        )

    assert mk("Apple beats").content_hash() != mk("Apple misses").content_hash()


def test_engagement_magnitude_is_non_negative_and_monotonic() -> None:
    assert Engagement().magnitude() == 0.0
    assert Engagement(score=10).magnitude() < Engagement(score=100).magnitude()
    # Replies are worth more than a passive upvote.
    assert Engagement(comments=10).magnitude() > Engagement(score=10).magnitude()


def test_dedupe_key_is_scoped_by_source() -> None:
    """Reddit and X ids can collide; the key must not."""
    common = {"kind": DocKind.SUBMISSION, "source_id": "123", "text": "x",
              "created_at": datetime.now(UTC)}
    a = RawDocument(source=Source.REDDIT, **common)
    b = RawDocument(source=Source.X, **{**common, "kind": DocKind.TWEET})
    assert a.dedupe_key != b.dedupe_key


# ------------------------------------------------------------ stage 2 -> 3 -> 4


@pytest.fixture(scope="module")
def stages(universe):
    return (
        TickerResolver(universe=universe, cfg=ResolutionConfig(universe_file="unused.csv")),
        SentimentEngine(SentimentConfig(enable_transformers=False)),
        MentionWeigher(AggregationConfig()),
    )


def _mentions(stages, doc: RawDocument) -> list[ScoredMention]:
    """Mirror the worker's path: resolve, score, weigh, build."""
    resolver, engine, weigher = stages
    matches = resolver.resolve(doc)
    if not matches:
        return []
    score = engine.score_document(doc)
    text = doc.full_text()
    return [
        ScoredMention(
            source=doc.source,
            kind=doc.kind,
            source_id=doc.source_id,
            ticker=m.ticker,
            created_at=doc.created_at,
            text=text,
            match_method=m.method,
            match_confidence=m.confidence,
            context_score=m.context_score,
            sentiment=score,
            engagement=doc.engagement,
            weight=weigher.weight(
                source=doc.source,
                engagement=doc.engagement,
                match_confidence=m.confidence,
                text_length=len(text),
                author=doc.author,
                kind=doc.kind.value,
            ),
            content_hash=doc.content_hash(),
        )
        for m in matches
    ]


def test_bullish_reddit_post_becomes_a_bullish_mention(stages) -> None:
    doc = RawDocument(
        source=Source.REDDIT,
        kind=DocKind.SUBMISSION,
        source_id="t3_a",
        title="NVDA earnings play",
        text="loading up on $NVDA calls, data center revenue is going to crush estimates",
        created_at=datetime.now(UTC),
        channel="wallstreetbets",
        author="trader",
        engagement=Engagement(score=500, comments=120),
    )
    mentions = _mentions(stages, doc)
    assert [m.ticker for m in mentions] == ["NVDA"]
    assert mentions[0].sentiment.compound > 0
    assert mentions[0].sentiment.label == "bullish"
    assert mentions[0].weight > 1.0


def test_bearish_headline_becomes_a_bearish_mention(stages) -> None:
    doc = RawDocument(
        source=Source.NEWS,
        kind=DocKind.HEADLINE,
        source_id="news_a",
        title="Tesla cuts guidance as deliveries miss estimates",
        text="Tesla cuts guidance as deliveries miss estimates",
        created_at=datetime.now(UTC),
        channel="https://example.test/rss",
        meta={"headline": "Tesla cuts guidance as deliveries miss estimates"},
    )
    mentions = _mentions(stages, doc)
    assert [m.ticker for m in mentions] == ["TSLA"]
    assert mentions[0].sentiment.compound < 0


def test_an_off_topic_post_produces_no_mentions(stages) -> None:
    """The fruit post must not reach storage at all."""
    doc = RawDocument(
        source=Source.REDDIT,
        kind=DocKind.COMMENT,
        source_id="t1_a",
        text="I ate an apple and made apple pie, delicious",
        created_at=datetime.now(UTC),
        channel="food",
    )
    assert _mentions(stages, doc) == []


def test_a_multi_ticker_post_produces_one_mention_per_ticker(stages) -> None:
    doc = RawDocument(
        source=Source.REDDIT,
        kind=DocKind.SUBMISSION,
        source_id="t3_b",
        text="$NVDA and $AAPL both reporting this week, buying calls on both",
        created_at=datetime.now(UTC),
        channel="wallstreetbets",
    )
    mentions = _mentions(stages, doc)
    assert sorted(m.ticker for m in mentions) == ["AAPL", "NVDA"]
    # They share the document's sentiment; the span is kept for later per-clause work.
    assert mentions[0].sentiment.compound == mentions[1].sentiment.compound


def test_cashtag_mentions_outweigh_name_mentions(stages) -> None:
    """Match confidence has to reach the aggregation weight."""
    common = {
        "source": Source.REDDIT,
        "kind": DocKind.SUBMISSION,
        "created_at": datetime.now(UTC),
        "channel": "wallstreetbets",
        "author": "trader",
        "engagement": Engagement(score=100),
    }
    cashtag = _mentions(stages, RawDocument(
        source_id="a", text="$AAPL earnings tomorrow, buying calls here", **common))
    name = _mentions(stages, RawDocument(
        source_id="b", text="Apple earnings tomorrow, buying calls here", **common))
    assert cashtag and name
    assert cashtag[0].weight > name[0].weight


def test_polymarket_price_reaches_the_mention(stages) -> None:
    doc = RawDocument(
        source=Source.POLYMARKET,
        kind=DocKind.MARKET,
        source_id="mkt_1:0.82",
        title="Will NVDA beat Q4 estimates?",
        text="Will NVDA beat Q4 estimates?",
        created_at=datetime.now(UTC),
        channel="business",
        engagement=Engagement(volume_usd=400_000),
        meta={"implied_probability": 0.82, "question_direction": 1},
    )
    mentions = _mentions(stages, doc)
    assert [m.ticker for m in mentions] == ["NVDA"]
    assert mentions[0].sentiment.model_name == "polymarket-implied"
    assert mentions[0].sentiment.compound > 0.3


def test_mentions_are_scored_in_one_batch(stages) -> None:
    """The worker scores the whole batch at once; order must be preserved."""
    resolver, engine, _ = stages
    docs = [
        RawDocument(source=Source.REDDIT, kind=DocKind.SUBMISSION, source_id="a",
                    text="$NVDA calls printing, to the moon",
                    created_at=datetime.now(UTC), channel="wallstreetbets"),
        RawDocument(source=Source.NEWS, kind=DocKind.HEADLINE, source_id="b",
                    title="Tesla cuts guidance", text="Tesla cuts guidance",
                    created_at=datetime.now(UTC)),
        RawDocument(source=Source.REDDIT, kind=DocKind.SUBMISSION, source_id="c",
                    text="$AAPL puts, rug pull incoming",
                    created_at=datetime.now(UTC), channel="wallstreetbets"),
    ]
    resolved = resolver.resolve_batch(docs)
    assert len(resolved) == 3
    scores = engine.score_documents([d for d, _ in resolved])
    assert scores[0].compound > 0
    assert scores[1].compound < 0
    assert scores[2].compound < 0


def test_match_method_survives_to_the_mention(stages) -> None:
    doc = RawDocument(
        source=Source.REDDIT, kind=DocKind.SUBMISSION, source_id="a",
        text="$GME squeeze incoming", created_at=datetime.now(UTC), channel="wallstreetbets",
    )
    assert _mentions(stages, doc)[0].match_method is MatchMethod.CASHTAG


def test_old_documents_still_produce_mentions(stages) -> None:
    """Backfilled content is scored the same; decay happens at read time."""
    doc = RawDocument(
        source=Source.REDDIT, kind=DocKind.SUBMISSION, source_id="a",
        text="$NVDA calls printing", created_at=datetime.now(UTC) - timedelta(days=30),
        channel="wallstreetbets",
    )
    mentions = _mentions(stages, doc)
    assert len(mentions) == 1
    assert mentions[0].created_at < datetime.now(UTC) - timedelta(days=29)

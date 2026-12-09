"""Collector behaviour: cursors, parsing, and the rules that make polling safe."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from adanos.collectors.base import BaseCollector, FetchPage
from adanos.collectors.cursors import Cursor, InMemoryCursorStore
from adanos.collectors.polymarket import PolymarketCollector, _parse_json_field
from adanos.collectors.x import XCollector, _iso
from adanos.config import NewsConfig, PolymarketConfig, RateLimitConfig, RetryConfig, XConfig
from adanos.schemas import DocKind, RawDocument, Source


class FakeProducer:
    """Stands in for the Redis producer; records what would be published."""

    def __init__(self) -> None:
        self.published: list[RawDocument] = []

    async def publish_many(self, docs: list[RawDocument]) -> int:
        self.published.extend(docs)
        return len(docs)

    async def close(self) -> None:
        return None


class ScriptedCollector(BaseCollector):
    """A collector whose pages are supplied by the test."""

    source = Source.REDDIT

    def __init__(self, producer, cursors, pages: list[FetchPage]) -> None:
        super().__init__(
            producer=producer,
            cursors=cursors,
            rate_limit=RateLimitConfig(rate=1000, capacity=1000),
            retry=RetryConfig(attempts=2, initial_backoff=0.01),
            poll_interval=0.01,
        )
        self._pages = pages
        self.calls = 0

    def channels(self) -> list[str]:
        return ["testsub"]

    async def fetch_new(self, channel: str, cursor: Cursor) -> FetchPage:
        self.calls += 1
        return self._pages.pop(0) if self._pages else FetchPage()

    async def fetch_older(self, channel: str, cursor: Cursor) -> FetchPage:
        self.calls += 1
        return self._pages.pop(0) if self._pages else FetchPage()


def _doc(source_id: str, minutes_ago: float = 0) -> RawDocument:
    return RawDocument(
        source=Source.REDDIT,
        kind=DocKind.SUBMISSION,
        source_id=source_id,
        text="NVDA calls",
        created_at=datetime.now(UTC) - timedelta(minutes=minutes_ago),
        channel="testsub",
    )


# ------------------------------------------------------------------- cursors


def test_cursor_is_new_on_a_cold_start() -> None:
    assert Cursor(source="reddit").is_new(datetime.now(UTC)) is True


def test_cursor_rejects_content_at_or_before_the_watermark() -> None:
    mark = datetime.now(UTC)
    cursor = Cursor(source="reddit", last_seen_at=mark)
    assert cursor.is_new(mark) is False
    assert cursor.is_new(mark - timedelta(seconds=1)) is False
    assert cursor.is_new(mark + timedelta(seconds=1)) is True


async def test_watermark_only_moves_forward() -> None:
    """A stale page arriving late must not drag the cursor back."""
    store = InMemoryCursorStore()
    cursor = await store.load("reddit", "testsub")
    newer = datetime.now(UTC)
    await store.advance(cursor, newest=newer)
    await store.advance(cursor, newest=newer - timedelta(hours=2))
    assert cursor.last_seen_at == newer


async def test_backfill_watermark_only_moves_backward() -> None:
    store = InMemoryCursorStore()
    cursor = await store.load("reddit", "testsub")
    old = datetime.now(UTC) - timedelta(days=5)
    await store.retreat(cursor, old)
    await store.retreat(cursor, old + timedelta(days=1))
    assert cursor.backfill_until == old


# ------------------------------------------------------------------ poll loop


async def test_poll_publishes_only_content_past_the_watermark() -> None:
    """Sources re-serve overlapping pages constantly; those must not re-publish."""
    producer = FakeProducer()
    store = InMemoryCursorStore()
    cursor = await store.load("reddit", "testsub")
    cursor.last_seen_at = datetime.now(UTC) - timedelta(minutes=5)

    page = FetchPage(documents=[_doc("new", 1), _doc("old", 60)])
    collector = ScriptedCollector(producer, store, [page])

    published = await collector.poll_once()
    assert published == 1
    assert [d.source_id for d in producer.published] == ["new"]


async def test_a_failing_channel_does_not_stop_the_poll() -> None:
    """A private subreddit must not take the other 79 down with it."""
    producer = FakeProducer()
    store = InMemoryCursorStore()

    class Broken(ScriptedCollector):
        def channels(self) -> list[str]:
            return ["bad", "good"]

        async def fetch_new(self, channel: str, cursor: Cursor) -> FetchPage:
            if channel == "bad":
                raise RuntimeError("403 private")
            return FetchPage(documents=[_doc("ok")])

    collector = Broken(producer, store, [])
    assert await collector.poll_once() == 1
    assert collector.stats.errors == 1


async def test_backfill_stops_when_it_reaches_the_target() -> None:
    producer = FakeProducer()
    store = InMemoryCursorStore()
    pages = [
        FetchPage(documents=[_doc("a", 10)], has_more=True),
        FetchPage(documents=[_doc("b", 60 * 24 * 10)], has_more=True),  # 10 days old
    ]
    collector = ScriptedCollector(producer, store, pages)

    await collector.backfill(datetime.now(UTC) - timedelta(days=7))
    assert collector.calls == 2  # stopped at the page that crossed the target
    cursor = await store.load("reddit", "testsub")
    assert cursor.backfill_done is True


async def test_backfill_stops_on_an_empty_page() -> None:
    """Reddit's listing cap shows up as an empty page, not an error."""
    producer = FakeProducer()
    store = InMemoryCursorStore()
    collector = ScriptedCollector(producer, store, [FetchPage(documents=[])])
    await collector.backfill(datetime.now(UTC) - timedelta(days=365))
    assert (await store.load("reddit", "testsub")).backfill_done is True


async def test_unsupported_backfill_reports_rather_than_loops() -> None:
    producer = FakeProducer()
    store = InMemoryCursorStore()

    class NoBackfill(ScriptedCollector):
        async def fetch_older(self, channel: str, cursor: Cursor) -> FetchPage:
            raise NotImplementedError("no history available")

    collector = NoBackfill(producer, store, [])
    assert await collector.backfill(datetime.now(UTC) - timedelta(days=7)) == 0


async def test_every_request_goes_through_the_rate_limiter() -> None:
    producer = FakeProducer()
    store = InMemoryCursorStore()
    collector = ScriptedCollector(producer, store, [])
    before = collector.bucket.total_acquired

    async def call() -> str:
        return "done"

    assert await collector.guarded(call) == "done"
    assert collector.bucket.total_acquired == before + 1


# -------------------------------------------------------------------------- X


def test_x_batches_cashtags_into_or_queries() -> None:
    collector = XCollector(XConfig(bearer_token="t", cashtag_batch_size=3), None, None)
    collector.set_cashtags(["AAPL", "NVDA", "TSLA", "GME"])
    assert collector.channels() == ["batch:0", "batch:1"]


def test_x_query_excludes_retweets() -> None:
    """Retweets would count one opinion many times."""
    collector = XCollector(XConfig(bearer_token="t"), None, None)
    query = collector._query_for(["AAPL", "NVDA"])
    assert "$AAPL OR $NVDA" in query
    assert "-is:retweet" in query


def test_x_timestamps_are_rfc3339_with_z() -> None:
    stamped = _iso(datetime(2026, 3, 4, 5, 6, 7, 123456, tzinfo=UTC))
    assert stamped == "2026-03-04T05:06:07Z"


def test_x_parses_a_search_response() -> None:
    collector = XCollector(XConfig(bearer_token="t"), None, None)
    payload = {
        "data": [
            {
                "id": "1",
                "text": "$NVDA to the moon",
                "created_at": "2026-01-02T03:04:05.000Z",
                "author_id": "99",
                "lang": "en",
                "public_metrics": {"like_count": 10, "reply_count": 2, "retweet_count": 5},
                "entities": {"cashtags": [{"tag": "NVDA"}]},
            }
        ],
        "includes": {
            "users": [
                {"id": "99", "username": "trader", "public_metrics": {"followers_count": 1234}}
            ]
        },
        "meta": {"newest_id": "1"},
    }
    page = collector._parse_search(payload, "batch:0")
    assert len(page.documents) == 1
    doc = page.documents[0]
    assert doc.source_id == "1"
    assert doc.author == "trader"
    assert doc.engagement.followers == 1234
    assert doc.engagement.shares == 5
    assert doc.meta["cashtags"] == ["NVDA"]


def test_x_skips_tweets_with_no_text() -> None:
    collector = XCollector(XConfig(bearer_token="t"), None, None)
    payload = {"data": [{"id": "1", "text": "  ", "created_at": "2026-01-02T03:04:05Z"}]}
    assert collector._parse_search(payload, "batch:0").documents == []


# ----------------------------------------------------------------- Polymarket


def test_gamma_json_encoded_fields_are_parsed() -> None:
    """Gamma ships `outcomes` as a JSON string, not a list."""
    assert _parse_json_field('["Yes", "No"]') == ["Yes", "No"]
    assert _parse_json_field('["0.82", "0.18"]') == ["0.82", "0.18"]
    assert _parse_json_field(None) == []
    assert _parse_json_field("not json") == []


def test_yes_probability_reads_the_labelled_outcome() -> None:
    assert PolymarketCollector._yes_probability(["No", "Yes"], [0.3, 0.7]) == pytest.approx(0.7)
    assert PolymarketCollector._yes_probability(["Yes", "No"], [0.82, 0.18]) == pytest.approx(0.82)


def test_yes_probability_falls_back_to_the_first_side() -> None:
    assert PolymarketCollector._yes_probability(["A", "B"], [0.6, 0.4]) == pytest.approx(0.6)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Will NVDA beat Q4 estimates?", 1),
        ("Will TSLA miss delivery targets?", -1),
        ("Will AAPL reach a record high?", 1),
        ("Will INTC be delisted?", -1),
        ("Will the CEO resign?", -1),
        ("Who will be the next CEO?", 0),
    ],
)
def test_question_direction(question: str, expected: int) -> None:
    """Whether a 'Yes' is good or bad for the asset."""
    assert PolymarketCollector._question_direction(question) == expected


def test_question_direction_uses_the_first_clause() -> None:
    """'beat estimates before it falls' is a bullish question."""
    assert PolymarketCollector._question_direction("Will it beat estimates before it falls?") == 1


# ---------------------------------------------------------------------- news


def test_news_feeds_load_from_file() -> None:
    cfg = NewsConfig(feed_file="data/news_feeds.txt", feeds=["https://example.test/rss"])
    from adanos.collectors.news import NewsCollector

    feeds = NewsCollector._load_feeds(cfg)
    assert "https://example.test/rss" in feeds
    # Comments and blanks in the file must not become feed URLs.
    assert all(f.startswith("http") for f in feeds)
    assert len(feeds) > 50


def test_news_cleans_html_out_of_titles() -> None:
    from adanos.collectors.news import _clean

    assert _clean("<b>Apple</b> beats&nbsp;estimates") == "Apple beats&nbsp;estimates"
    assert _clean("  spaced   out  ") == "spaced out"


def test_news_extracts_the_domain() -> None:
    from adanos.collectors.news import _domain

    assert _domain("https://www.reuters.com/markets/x") == "reuters.com"
    assert _domain("not a url") == ""

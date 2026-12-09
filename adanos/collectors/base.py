"""The shape every collector shares.

A collector is an async worker with two jobs:

  * `poll_once()` - fetch what is new since the cursor, publish it, advance.
  * `backfill()`  - walk backwards from the backfill watermark to a target date.

The base class owns the parts that are the same for every source: the token
bucket, the retry wrapper, cursor bookkeeping, publishing to the bus, and a
supervised run loop that survives a source going down.

A subclass implements `fetch_new` (and optionally `fetch_older`) and returns
`RawDocument`s. It never touches Redis, Postgres or the retry policy directly.
"""

from __future__ import annotations

import abc
import asyncio
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TypeVar

import httpx

from adanos.bus.streams import RawStreamProducer
from adanos.collectors.cursors import Cursor, CursorStore
from adanos.collectors.rate_limiter import AsyncTokenBucket
from adanos.collectors.retry import PermanentSourceError, classify_response, with_retries
from adanos.config import RateLimitConfig, RetryConfig
from adanos.logging_setup import get_logger
from adanos.schemas import RawDocument, Source

T = TypeVar("T")


@dataclass(slots=True)
class CollectorStats:
    polls: int = 0
    documents: int = 0
    published: int = 0
    errors: int = 0
    rate_limit_waits: float = 0.0
    last_poll_at: datetime | None = None
    last_error: str | None = None
    consecutive_errors: int = 0

    def as_dict(self) -> dict[str, object]:
        return {
            "polls": self.polls,
            "documents": self.documents,
            "published": self.published,
            "errors": self.errors,
            "rate_limit_waits": round(self.rate_limit_waits, 2),
            "last_poll_at": self.last_poll_at.isoformat() if self.last_poll_at else None,
            "last_error": self.last_error,
            "consecutive_errors": self.consecutive_errors,
        }


@dataclass(slots=True)
class FetchPage:
    """One page of results from a source."""

    documents: list[RawDocument] = field(default_factory=list)
    # The source's token for the *next* page, if it paginates.
    next_cursor: str | None = None
    # False when the source says there is nothing further in this direction.
    has_more: bool = False

    @property
    def newest(self) -> datetime | None:
        return max((d.created_at for d in self.documents), default=None)

    @property
    def oldest(self) -> datetime | None:
        return min((d.created_at for d in self.documents), default=None)


class BaseCollector(abc.ABC):
    """Base for every source collector."""

    source: Source

    def __init__(
        self,
        producer: RawStreamProducer,
        cursors: CursorStore,
        rate_limit: RateLimitConfig,
        retry: RetryConfig,
        poll_interval: float = 60.0,
    ) -> None:
        self._producer = producer
        self._cursors = cursors
        self._retry_cfg = retry
        self.poll_interval = poll_interval
        self.bucket = AsyncTokenBucket(
            rate=rate_limit.rate,
            capacity=rate_limit.capacity,
            name=f"{self.source.value}",
        )
        self.stats = CollectorStats()
        self.log = get_logger(f"collector.{self.source.value}")
        self._stopping = asyncio.Event()

    # ---------------------------------------------------------------- lifecycle

    async def setup(self) -> None:
        """Open clients. Called once before the first poll."""
        return None

    async def teardown(self) -> None:
        """Close clients. Always called, even after a failure."""
        return None

    def stop(self) -> None:
        self._stopping.set()

    @property
    def stopping(self) -> bool:
        return self._stopping.is_set()

    # ------------------------------------------------------------- subclass API

    @abc.abstractmethod
    def channels(self) -> list[str]:
        """The units this collector polls independently (subreddits, feeds, tags).

        Each gets its own cursor row. Return [""] for a source with one stream.
        """

    @abc.abstractmethod
    async def fetch_new(self, channel: str, cursor: Cursor) -> FetchPage:
        """Fetch content newer than the cursor. Called by `poll_once`."""

    async def fetch_older(self, channel: str, cursor: Cursor) -> FetchPage:
        """Fetch content older than the backfill watermark.

        Sources with no historical access (X recent search, RSS) leave this as is;
        `backfill` reports them as unsupported rather than looping pointlessly.
        """
        raise NotImplementedError(f"{self.source.value} does not support backfill")

    # ------------------------------------------------------------------ helpers

    async def guarded(
        self,
        fn: Callable[[], Awaitable[T]],
        *,
        tokens: float = 1.0,
    ) -> T:
        """Take a token, then call `fn` under the retry policy.

        Every outbound request in a subclass goes through here, so rate limiting
        and backoff cannot be forgotten at a call site.
        """
        waited = await self.bucket.acquire(tokens)
        self.stats.rate_limit_waits += waited

        async def on_rate_limit(seconds: float) -> None:
            # Drain the bucket so the retry does not fire into a closed window.
            self.bucket.penalise(seconds)
            self.stats.rate_limit_waits += seconds

        return await with_retries(fn, self._retry_cfg, on_rate_limit=on_rate_limit)

    async def get_json(
        self,
        client: httpx.AsyncClient,
        url: str,
        *,
        params: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
    ) -> object:
        """Rate-limited, retried GET returning parsed JSON."""

        async def _call() -> object:
            response = await client.get(url, params=params, headers=headers)
            classify_response(response)
            return response.json()

        return await self.guarded(_call)

    async def publish(self, documents: list[RawDocument]) -> int:
        """Push documents onto the bus. Duplicates are dropped by the producer."""
        if not documents:
            return 0
        published = await self._producer.publish_many(documents)
        self.stats.documents += len(documents)
        self.stats.published += published
        return published

    # -------------------------------------------------------------- poll / loop

    async def poll_once(self) -> int:
        """One pass over every channel. Returns documents published."""
        total = 0
        for channel in self.channels():
            if self.stopping:
                break
            total += await self._poll_channel(channel)
        self.stats.polls += 1
        self.stats.last_poll_at = datetime.now(UTC)
        return total

    async def _poll_channel(self, channel: str) -> int:
        cursor = await self._cursors.load(self.source.value, channel)
        try:
            page = await self.fetch_new(channel, cursor)
        except PermanentSourceError as exc:
            # A bad feed or a dead subreddit: record it and move on, do not retry.
            self.stats.errors += 1
            self.stats.last_error = str(exc)
            await self._cursors.record_error(cursor, str(exc))
            self.log.error("collector.channel_permanent_error", channel=channel, error=str(exc))
            return 0
        except Exception as exc:  # noqa: BLE001 - one channel must not kill the loop
            self.stats.errors += 1
            self.stats.consecutive_errors += 1
            self.stats.last_error = str(exc)
            await self._cursors.record_error(cursor, str(exc))
            self.log.error("collector.channel_error", channel=channel, error=str(exc))
            return 0

        # Only publish what is genuinely past the watermark; sources re-serve
        # overlapping pages constantly.
        fresh = [d for d in page.documents if cursor.is_new(d.created_at)]
        published = await self.publish(fresh)

        if page.documents:
            await self._cursors.advance(
                cursor,
                newest=page.newest,
                token=page.next_cursor,
                count=len(page.documents),
            )
        self.stats.consecutive_errors = 0
        if published:
            self.log.info(
                "collector.polled",
                channel=channel,
                fetched=len(page.documents),
                fresh=len(fresh),
                published=published,
            )
        return published

    async def run(self) -> None:
        """Poll on an interval until stopped. Survives transient source outages."""
        await self.setup()
        self.log.info(
            "collector.started",
            channels=len(self.channels()),
            interval=self.poll_interval,
            rate=self.bucket.rate,
        )
        try:
            while not self.stopping:
                try:
                    await self.poll_once()
                except Exception as exc:  # noqa: BLE001 - the loop itself must not die
                    self.stats.errors += 1
                    self.stats.consecutive_errors += 1
                    self.stats.last_error = str(exc)
                    self.log.error("collector.poll_failed", error=str(exc), exc_info=True)

                await self._sleep_until_next_poll()
        finally:
            await self.teardown()
            self.log.info("collector.stopped", **self.stats.as_dict())

    async def _sleep_until_next_poll(self) -> None:
        """Sleep the interval, with jitter, and longer when the source is failing."""
        delay = self.poll_interval
        if self.stats.consecutive_errors:
            # Circuit-breaker-ish: back off up to 8x while a source is down.
            delay *= min(8, 2 ** self.stats.consecutive_errors)
        delay *= 1 + random.uniform(-0.1, 0.1)
        try:
            await asyncio.wait_for(self._stopping.wait(), timeout=delay)
        except TimeoutError:
            return

    # ----------------------------------------------------------------- backfill

    async def backfill(
        self,
        until: datetime,
        *,
        channel: str | None = None,
        max_pages: int = 1000,
    ) -> int:
        """Walk backwards to `until`, publishing as it goes.

        Resumable: the backfill watermark is persisted after every page, so a
        restart picks up where it stopped instead of re-reading from the top.
        """
        channels = [channel] if channel else self.channels()
        total = 0
        for chan in channels:
            if self.stopping:
                break
            total += await self._backfill_channel(chan, until, max_pages)
        return total

    async def _backfill_channel(self, channel: str, until: datetime, max_pages: int) -> int:
        cursor = await self._cursors.load(self.source.value, channel)
        if cursor.backfill_done and cursor.backfill_until and cursor.backfill_until <= until:
            self.log.info("collector.backfill_already_complete", channel=channel)
            return 0

        published = 0
        for page_num in range(max_pages):
            if self.stopping:
                break
            try:
                page = await self.fetch_older(channel, cursor)
            except NotImplementedError:
                self.log.warning("collector.backfill_unsupported", channel=channel)
                return published
            except PermanentSourceError as exc:
                self.log.error("collector.backfill_permanent_error", channel=channel, error=str(exc))
                return published

            if not page.documents:
                await self._cursors.mark_backfill_done(cursor)
                break

            published += await self.publish(page.documents)
            oldest = page.oldest
            if oldest is not None:
                await self._cursors.retreat(cursor, oldest, count=len(page.documents))

            self.log.info(
                "collector.backfill_page",
                channel=channel,
                page=page_num,
                docs=len(page.documents),
                oldest=oldest.isoformat() if oldest else None,
            )

            if oldest is not None and oldest <= until:
                await self._cursors.mark_backfill_done(cursor)
                break
            if not page.has_more:
                await self._cursors.mark_backfill_done(cursor)
                break

        return published

    async def iter_backfill(
        self, until: datetime, channel: str | None = None
    ) -> AsyncIterator[RawDocument]:
        """Backfill as a stream of documents, for one-off exports and tests."""
        channels = [channel] if channel else self.channels()
        for chan in channels:
            cursor = await self._cursors.load(self.source.value, chan)
            while not self.stopping:
                page = await self.fetch_older(chan, cursor)
                if not page.documents:
                    return
                for doc in page.documents:
                    yield doc
                oldest = page.oldest
                if oldest is not None:
                    await self._cursors.retreat(cursor, oldest, count=len(page.documents))
                    if oldest <= until:
                        return
                if not page.has_more:
                    return

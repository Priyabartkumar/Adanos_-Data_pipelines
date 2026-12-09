"""Financial news collector: RSS/Atom feeds and optionally NewsAPI.

100+ feeds are polled concurrently with a shared token bucket and a semaphore,
so one slow publisher does not hold up the round. Each feed is a channel with
its own cursor keyed on the newest entry timestamp.

Headlines are the unit of scoring. The body is kept when a feed supplies a
summary, because "Q3 revenue misses" and the paragraph under it disagree often
enough to matter, but the title carries most of the institutional tone.
"""

from __future__ import annotations

import asyncio
import calendar
import hashlib
import re
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import feedparser
import httpx

from adanos.bus.streams import RawStreamProducer
from adanos.collectors.base import BaseCollector, FetchPage
from adanos.collectors.cursors import Cursor, CursorStore
from adanos.collectors.retry import PermanentSourceError, TransientSourceError, classify_response
from adanos.config import NewsConfig
from adanos.schemas import DocKind, RawDocument, Source

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


class NewsCollector(BaseCollector):
    source = Source.NEWS

    def __init__(
        self,
        cfg: NewsConfig,
        producer: RawStreamProducer,
        cursors: CursorStore,
    ) -> None:
        super().__init__(
            producer=producer,
            cursors=cursors,
            rate_limit=cfg.rate_limit,
            retry=cfg.retry,
            poll_interval=cfg.poll_interval,
        )
        self._cfg = cfg
        self._client: httpx.AsyncClient | None = None
        self._feeds = self._load_feeds(cfg)
        self._semaphore = asyncio.Semaphore(cfg.concurrency)
        # ETag / Last-Modified per feed: most publishers honour them, which turns
        # a poll into a 304 and costs nothing.
        self._conditional: dict[str, dict[str, str]] = {}

    @staticmethod
    def _load_feeds(cfg: NewsConfig) -> list[str]:
        feeds = list(cfg.feeds)
        if cfg.feed_file:
            path = Path(cfg.feed_file)
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    url = line.strip()
                    if url and not url.startswith("#"):
                        feeds.append(url)
        return list(dict.fromkeys(feeds))

    def channels(self) -> list[str]:
        channels = list(self._feeds)
        if self._cfg.newsapi_enabled and self._cfg.newsapi_key:
            channels.append("newsapi")
        return channels

    async def setup(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self._cfg.request_timeout),
            follow_redirects=True,
            headers={"User-Agent": "adanos-pipeline/0.1 (+rss reader)"},
        )
        self.log.info("news.ready", feeds=len(self._feeds), newsapi=self._cfg.newsapi_enabled)

    async def teardown(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def poll_once(self) -> int:
        """Poll every feed concurrently rather than one at a time."""
        channels = self.channels()
        if not channels:
            return 0

        async def _one(channel: str) -> int:
            async with self._semaphore:
                return await self._poll_channel(channel)

        results = await asyncio.gather(*(_one(c) for c in channels), return_exceptions=True)
        total = 0
        for channel, result in zip(channels, results, strict=True):
            if isinstance(result, BaseException):
                self.stats.errors += 1
                self.stats.last_error = str(result)
                self.log.error("news.feed_failed", feed=channel, error=str(result))
            else:
                total += result

        self.stats.polls += 1
        self.stats.last_poll_at = datetime.now(UTC)
        return total

    async def fetch_new(self, channel: str, cursor: Cursor) -> FetchPage:
        if channel == "newsapi":
            return await self._fetch_newsapi(cursor)
        return await self._fetch_feed(channel, cursor)

    # ---------------------------------------------------------------------- RSS

    async def _fetch_feed(self, url: str, cursor: Cursor) -> FetchPage:
        if self._client is None:
            raise TransientSourceError("news client not initialised")

        async def _call() -> tuple[bytes, dict[str, str]] | None:
            headers: dict[str, str] = {}
            cond = self._conditional.get(url, {})
            if cond.get("etag"):
                headers["If-None-Match"] = cond["etag"]
            if cond.get("last_modified"):
                headers["If-Modified-Since"] = cond["last_modified"]

            response = await self._client.get(url, headers=headers)
            if response.status_code == 304:
                return None
            classify_response(response)
            return response.content, dict(response.headers)

        result = await self.guarded(_call)
        if result is None:
            return FetchPage(documents=[], has_more=False)

        content, headers = result
        # Remember the validators for the next poll.
        validators: dict[str, str] = {}
        if headers.get("etag"):
            validators["etag"] = headers["etag"]
        if headers.get("last-modified"):
            validators["last_modified"] = headers["last-modified"]
        if validators:
            self._conditional[url] = validators

        return FetchPage(documents=self._parse_feed(content, url, cursor), has_more=False)

    def _parse_feed(self, content: bytes, feed_url: str, cursor: Cursor) -> list[RawDocument]:
        parsed = feedparser.parse(content)
        if parsed.bozo and not parsed.entries:
            raise PermanentSourceError(
                f"unparseable feed {feed_url}: {getattr(parsed, 'bozo_exception', 'unknown')}"
            )

        feed_title = (parsed.feed.get("title") or _domain(feed_url)) if parsed.feed else _domain(feed_url)
        docs: list[RawDocument] = []

        for entry in parsed.entries:
            title = _clean(entry.get("title") or "")
            if not title:
                continue
            created = _entry_time(entry)
            if created is None:
                # No date at all: treat as now, but only once, since dedupe is on id.
                created = datetime.now(UTC)
            if not cursor.is_new(created):
                continue

            link = entry.get("link") or ""
            summary = _clean(entry.get("summary") or entry.get("description") or "")
            docs.append(
                RawDocument(
                    source=Source.NEWS,
                    kind=DocKind.HEADLINE,
                    source_id=_article_id(entry, link, title),
                    title=title,
                    # Headline first: the scorer weights it, the summary adds context.
                    text=f"{title}. {summary}".strip() if summary else title,
                    url=link or None,
                    author=_clean(entry.get("author") or "") or None,
                    created_at=created,
                    channel=feed_url,
                    meta={
                        "publisher": feed_title,
                        "domain": _domain(link or feed_url),
                        "tags": [t.get("term") for t in entry.get("tags", []) or [] if t.get("term")],
                        "has_summary": bool(summary),
                        "headline": title,
                    },
                )
            )
        return docs

    # ------------------------------------------------------------------ NewsAPI

    async def _fetch_newsapi(self, cursor: Cursor) -> FetchPage:
        if self._client is None:
            raise TransientSourceError("news client not initialised")
        if not self._cfg.newsapi_key:
            raise PermanentSourceError("newsapi_key not configured")

        since = cursor.last_seen_at or datetime.now(UTC) - timedelta(hours=1)
        params: dict[str, Any] = {
            "q": self._cfg.newsapi_query,
            "from": since.astimezone(UTC).replace(microsecond=0).isoformat(),
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": 100,
        }
        payload = await self.get_json(
            self._client,
            f"{self._cfg.newsapi_base_url}/everything",
            params=params,
            headers={"X-Api-Key": self._cfg.newsapi_key},
        )
        if not isinstance(payload, dict):
            raise TransientSourceError("unexpected newsapi response")
        if payload.get("status") == "error":
            raise PermanentSourceError(f"newsapi: {payload.get('message')}")

        docs: list[RawDocument] = []
        for article in payload.get("articles", []) or []:
            title = _clean(article.get("title") or "")
            published = article.get("publishedAt")
            if not title or not published:
                continue
            created = _parse_iso(published)
            if not cursor.is_new(created):
                continue
            url = article.get("url") or ""
            description = _clean(article.get("description") or "")
            docs.append(
                RawDocument(
                    source=Source.NEWS,
                    kind=DocKind.HEADLINE,
                    source_id=f"newsapi:{hashlib.sha256(url.encode()).hexdigest()[:24]}",
                    title=title,
                    text=f"{title}. {description}".strip() if description else title,
                    url=url or None,
                    author=article.get("author"),
                    created_at=created,
                    channel="newsapi",
                    meta={
                        "publisher": (article.get("source") or {}).get("name"),
                        "domain": _domain(url),
                        "headline": title,
                    },
                )
            )
        return FetchPage(documents=docs, has_more=False)


# ------------------------------------------------------------------- utilities


def _clean(text: str) -> str:
    """Strip tags and collapse whitespace; feeds ship HTML in title fields."""
    return _WS_RE.sub(" ", _TAG_RE.sub(" ", text)).strip()


def _domain(url: str) -> str:
    try:
        return (urlparse(url).netloc or "").lower().removeprefix("www.")
    except ValueError:
        return ""


def _article_id(entry: dict[str, Any], link: str, title: str) -> str:
    """Prefer the feed's own guid; fall back to a hash of link or title.

    Syndicated articles arrive under several URLs; the content hash on the
    document catches those downstream.
    """
    guid = entry.get("id") or entry.get("guid")
    basis = str(guid or link or title)
    return f"news:{hashlib.sha256(basis.encode('utf-8')).hexdigest()[:24]}"


def _entry_time(entry: dict[str, Any]) -> datetime | None:
    for key in ("published_parsed", "updated_parsed", "created_parsed"):
        parsed = entry.get(key)
        if parsed:
            try:
                return datetime.fromtimestamp(calendar.timegm(parsed), tz=UTC)
            except (TypeError, ValueError, OverflowError):
                continue
    for key in ("published", "updated"):
        raw = entry.get(key)
        if raw:
            try:
                return _parse_iso(str(raw))
            except ValueError:
                continue
    return None


def _parse_iso(value: str) -> datetime:
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        dt = parsedate_to_datetime(value)
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)

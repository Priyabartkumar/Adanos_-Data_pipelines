"""X (Twitter) collector.

Two modes, both producing the same documents:

  * `search` - polls recent search with batched cashtag queries. Cheap, resumable
    with `since_id`, and the default. Reaches 7 days back on most access tiers.
  * `stream` - holds a filtered stream open and reads tweets as they land. Lower
    latency, but the rule set is capped and there is no replay on disconnect.

The cashtag universe is batched into OR-queries because a query has a length
limit; 20 cashtags per request keeps us inside it on every tier.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from adanos.bus.streams import RawStreamProducer
from adanos.collectors.base import BaseCollector, FetchPage
from adanos.collectors.cursors import Cursor, CursorStore
from adanos.collectors.retry import (
    PermanentSourceError,
    TransientSourceError,
    classify_response,
)
from adanos.config import XConfig
from adanos.schemas import DocKind, Engagement, RawDocument, Source

# Fields we need: metrics for weighting, author for credibility, lang to filter.
_TWEET_FIELDS = "created_at,public_metrics,lang,author_id,conversation_id,referenced_tweets,entities"
_USER_FIELDS = "username,public_metrics,verified"
_EXPANSIONS = "author_id"


class XCollector(BaseCollector):
    source = Source.X

    def __init__(
        self,
        cfg: XConfig,
        producer: RawStreamProducer,
        cursors: CursorStore,
        cashtags: list[str] | None = None,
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
        self._cashtags = [t.upper().lstrip("$") for t in (cashtags or [])]
        self._batches = self._build_batches()

    def set_cashtags(self, cashtags: list[str]) -> None:
        """Replace the watched universe; called after the ticker list loads."""
        self._cashtags = [t.upper().lstrip("$") for t in cashtags]
        self._batches = self._build_batches()
        self.log.info("x.cashtags_set", tickers=len(self._cashtags), batches=len(self._batches))

    def _build_batches(self) -> list[list[str]]:
        size = self._cfg.cashtag_batch_size
        return [self._cashtags[i : i + size] for i in range(0, len(self._cashtags), size)]

    def channels(self) -> list[str]:
        """One channel per cashtag batch, each with its own `since_id`."""
        if not self._batches:
            return []
        return [f"batch:{i}" for i in range(len(self._batches))]

    def _batch_for(self, channel: str) -> list[str]:
        try:
            index = int(channel.split(":", 1)[1])
            return self._batches[index]
        except (IndexError, ValueError) as exc:
            raise PermanentSourceError(f"unknown channel {channel}") from exc

    async def setup(self) -> None:
        if not self._cfg.bearer_token:
            raise PermanentSourceError("x bearer_token not configured")
        self._client = httpx.AsyncClient(
            base_url=self._cfg.base_url,
            headers={
                "Authorization": f"Bearer {self._cfg.bearer_token}",
                "User-Agent": "adanos-pipeline/0.1",
            },
            timeout=httpx.Timeout(30.0, read=90.0),
        )
        self.log.info("x.ready", mode=self._cfg.mode, batches=len(self._batches))

    async def teardown(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # ------------------------------------------------------------------- search

    def _query_for(self, cashtags: list[str]) -> str:
        """An OR-query over cashtags, excluding retweets and non-English noise."""
        tags = " OR ".join(f"${t}" for t in cashtags)
        return f"({tags}) -is:retweet lang:en"

    async def fetch_new(self, channel: str, cursor: Cursor) -> FetchPage:
        if self._client is None:
            raise TransientSourceError("x client not initialised")
        cashtags = self._batch_for(channel)

        params: dict[str, Any] = {
            "query": self._query_for(cashtags),
            "max_results": self._cfg.max_results,
            "tweet.fields": _TWEET_FIELDS,
            "user.fields": _USER_FIELDS,
            "expansions": _EXPANSIONS,
        }
        # since_id is exact and cheap; fall back to a time bound on a cold start.
        if cursor.cursor:
            params["since_id"] = cursor.cursor
        elif cursor.last_seen_at:
            params["start_time"] = _iso(cursor.last_seen_at)
        else:
            params["start_time"] = _iso(datetime.now(UTC) - timedelta(hours=1))

        payload = await self.get_json(self._client, "/tweets/search/recent", params=params)
        page = self._parse_search(payload, channel)

        # newest_id becomes the next since_id.
        meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
        page.next_cursor = meta.get("newest_id") or cursor.cursor
        page.has_more = bool(meta.get("next_token"))
        return page

    async def fetch_older(self, channel: str, cursor: Cursor) -> FetchPage:
        """Page backwards with `until_id`, inside the 7-day recent-search window."""
        if self._client is None:
            raise TransientSourceError("x client not initialised")
        cashtags = self._batch_for(channel)

        params: dict[str, Any] = {
            "query": self._query_for(cashtags),
            "max_results": self._cfg.max_results,
            "tweet.fields": _TWEET_FIELDS,
            "user.fields": _USER_FIELDS,
            "expansions": _EXPANSIONS,
        }
        if cursor.backfill_until:
            params["end_time"] = _iso(cursor.backfill_until)

        payload = await self.get_json(self._client, "/tweets/search/recent", params=params)
        page = self._parse_search(payload, channel)
        meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
        # Recent search covers 7 days; past that there is nothing more to walk.
        page.has_more = bool(page.documents) and bool(meta.get("oldest_id"))
        return page

    def _parse_search(self, payload: object, channel: str) -> FetchPage:
        if not isinstance(payload, dict):
            raise TransientSourceError("unexpected x response shape")
        if payload.get("errors") and not payload.get("data"):
            raise PermanentSourceError(f"x api errors: {json.dumps(payload['errors'])[:300]}")

        users = {
            u["id"]: u
            for u in payload.get("includes", {}).get("users", [])
            if isinstance(u, dict) and "id" in u
        }
        docs = [
            self._tweet_to_doc(tweet, users, channel)
            for tweet in payload.get("data", []) or []
            if isinstance(tweet, dict)
        ]
        return FetchPage(documents=[d for d in docs if d is not None])

    def _tweet_to_doc(
        self, tweet: dict[str, Any], users: dict[str, dict[str, Any]], channel: str
    ) -> RawDocument | None:
        text = tweet.get("text") or ""
        if not text.strip():
            return None
        created_raw = tweet.get("created_at")
        if not created_raw:
            return None

        metrics = tweet.get("public_metrics", {}) or {}
        author = users.get(str(tweet.get("author_id")), {})
        author_metrics = author.get("public_metrics", {}) or {}
        username = author.get("username")

        # Cashtags X already parsed: a free, exact signal for the resolver.
        cashtags = [
            c.get("tag", "").upper()
            for c in (tweet.get("entities", {}) or {}).get("cashtags", []) or []
            if c.get("tag")
        ]

        return RawDocument(
            source=Source.X,
            kind=DocKind.TWEET,
            source_id=str(tweet["id"]),
            text=text,
            url=f"https://x.com/{username}/status/{tweet['id']}" if username else None,
            author=username,
            lang=tweet.get("lang"),
            created_at=_parse_iso(created_raw),
            channel=channel,
            engagement=Engagement(
                score=int(metrics.get("like_count", 0) or 0),
                comments=int(metrics.get("reply_count", 0) or 0),
                shares=int(metrics.get("retweet_count", 0) or 0),
                views=int(metrics.get("impression_count", 0) or 0) or None,
                followers=int(author_metrics.get("followers_count", 0) or 0) or None,
            ),
            meta={
                "cashtags": cashtags,
                "conversation_id": tweet.get("conversation_id"),
                "is_reply": any(
                    r.get("type") == "replied_to" for r in tweet.get("referenced_tweets", []) or []
                ),
                "author_verified": bool(author.get("verified", False)),
                "quotes": int(metrics.get("quote_count", 0) or 0),
            },
        )

    # ------------------------------------------------------------------- stream

    async def run(self) -> None:
        """Stream mode holds one connection; search mode uses the base poll loop."""
        if self._cfg.mode != "stream":
            await super().run()
            return

        await self.setup()
        self.log.info("x.stream_started")
        try:
            while not self.stopping:
                try:
                    await self._consume_stream()
                except Exception as exc:  # noqa: BLE001 - reconnect, do not die
                    self.stats.errors += 1
                    self.stats.consecutive_errors += 1
                    self.stats.last_error = str(exc)
                    self.log.error("x.stream_error", error=str(exc))
                    await self._sleep_until_next_poll()
        finally:
            await self.teardown()

    async def sync_stream_rules(self) -> None:
        """Replace the stream's rules with the current cashtag batches."""
        if self._client is None:
            raise TransientSourceError("x client not initialised")

        async def _get() -> object:
            response = await self._client.get("/tweets/search/stream/rules")
            classify_response(response)
            return response.json()

        existing = await self.guarded(_get)
        ids = [r["id"] for r in (existing or {}).get("data", []) if isinstance(r, dict)]

        if ids:
            async def _delete() -> None:
                response = await self._client.post(
                    "/tweets/search/stream/rules", json={"delete": {"ids": ids}}
                )
                classify_response(response)

            await self.guarded(_delete)

        rules = [
            {"value": self._query_for(batch), "tag": f"batch:{i}"}
            for i, batch in enumerate(self._batches)
        ]
        if not rules:
            self.log.warning("x.no_stream_rules")
            return

        async def _add() -> None:
            response = await self._client.post(
                "/tweets/search/stream/rules", json={"add": rules}
            )
            classify_response(response)

        await self.guarded(_add)
        self.log.info("x.stream_rules_synced", rules=len(rules))

    async def _consume_stream(self) -> None:
        """Read the filtered stream, publishing in small batches."""
        if self._client is None:
            raise TransientSourceError("x client not initialised")
        await self.sync_stream_rules()

        params = {
            "tweet.fields": _TWEET_FIELDS,
            "user.fields": _USER_FIELDS,
            "expansions": _EXPANSIONS,
        }
        buffer: list[RawDocument] = []
        last_flush = asyncio.get_running_loop().time()

        async with self._client.stream(
            "GET", "/tweets/search/stream", params=params, timeout=httpx.Timeout(None, read=90.0)
        ) as response:
            classify_response(response)
            self.stats.consecutive_errors = 0
            async for line in response.aiter_lines():
                if self.stopping:
                    break
                if not line.strip():
                    # Keep-alive newline; X sends one every ~20s.
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue

                tweet = payload.get("data")
                if isinstance(tweet, dict):
                    users = {
                        u["id"]: u
                        for u in payload.get("includes", {}).get("users", [])
                        if isinstance(u, dict) and "id" in u
                    }
                    tag = next(
                        (m.get("tag", "stream") for m in payload.get("matching_rules", []) or []),
                        "stream",
                    )
                    doc = self._tweet_to_doc(tweet, users, tag)
                    if doc is not None:
                        buffer.append(doc)

                now = asyncio.get_running_loop().time()
                # Flush on size or age so latency stays bounded when volume is low.
                if len(buffer) >= 50 or (buffer and now - last_flush > 5.0):
                    await self.publish(buffer)
                    buffer = []
                    last_flush = now

        if buffer:
            await self.publish(buffer)


def _iso(dt: datetime) -> str:
    """X wants RFC3339 with a Z and no microseconds."""
    return dt.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_iso(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)

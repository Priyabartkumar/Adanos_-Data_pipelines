"""Redis Streams as the hand-off between collectors and the processing worker.

Why Streams and not a plain list: consumer groups give us at-least-once delivery
with explicit acks, so a worker crash mid-score does not lose the document, and
`XAUTOCLAIM` lets a healthy worker pick up what a dead one left pending.

The interface here is deliberately narrow (publish / read / ack / dead-letter)
so swapping in Kafka later means writing one new class, not touching callers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import redis.asyncio as aioredis
from redis.exceptions import ResponseError

from adanos.config import get_settings
from adanos.logging_setup import get_logger
from adanos.schemas import RawDocument

log = get_logger(__name__)

# Field name inside the stream entry holding the JSON payload.
_PAYLOAD = "doc"
_ATTEMPT = "attempt"


def make_redis(url: str | None = None) -> aioredis.Redis:
    """A decoded-response client. Callers own closing it."""
    settings = get_settings()
    return aioredis.from_url(
        url or settings.redis.url,
        decode_responses=True,
        health_check_interval=30,
    )


@dataclass(slots=True)
class StreamMessage:
    """A document read off the stream, with what is needed to ack it."""

    message_id: str
    # None for a tombstone: a trimmed or undecodable entry that only needs an ack.
    document: RawDocument | None
    attempt: int = 1


class RawStreamProducer:
    """Collector-side writer. One instance is shared by all collectors."""

    def __init__(self, redis: aioredis.Redis | None = None) -> None:
        settings = get_settings()
        self._cfg = settings.redis
        self._redis = redis or make_redis(self._cfg.url)
        self._owns_redis = redis is None
        self.published = 0
        self.deduped = 0

    @property
    def redis(self) -> aioredis.Redis:
        return self._redis

    async def publish(self, doc: RawDocument) -> str | None:
        """Append one document. Returns its stream id, or None if a duplicate."""
        if not await self._claim(doc.dedupe_key):
            self.deduped += 1
            return None
        message_id = await self._redis.xadd(
            self._cfg.raw_stream,
            {_PAYLOAD: doc.model_dump_json(), _ATTEMPT: "1"},
            maxlen=self._cfg.maxlen,
            approximate=True,
        )
        self.published += 1
        return message_id

    async def publish_many(self, docs: list[RawDocument]) -> int:
        """Publish a batch in two round trips: one to claim keys, one to append."""
        if not docs:
            return 0
        fresh = await self._claim_many(docs)
        self.deduped += len(docs) - len(fresh)
        if not fresh:
            return 0

        pipe = self._redis.pipeline(transaction=False)
        for doc in fresh:
            pipe.xadd(
                self._cfg.raw_stream,
                {_PAYLOAD: doc.model_dump_json(), _ATTEMPT: "1"},
                maxlen=self._cfg.maxlen,
                approximate=True,
            )
        await pipe.execute()
        self.published += len(fresh)
        log.debug("bus.published", count=len(fresh), skipped=len(docs) - len(fresh))
        return len(fresh)

    async def _claim_many(self, docs: list[RawDocument]) -> list[RawDocument]:
        """Claim every key in one pipeline; return only the documents not seen before."""
        pipe = self._redis.pipeline(transaction=False)
        for doc in docs:
            pipe.set(f"adanos:seen:{doc.dedupe_key}", "1", nx=True, ex=7 * 24 * 3600)
        results = await pipe.execute()
        # A document can appear twice inside one batch; the first SETNX wins.
        return [doc for doc, won in zip(docs, results, strict=True) if won]

    async def _claim(self, dedupe_key: str) -> bool:
        """True the first time a key is seen. A 7-day SETNX keeps replays cheap.

        Dedupe lives here rather than in the worker so a re-polled page of
        Reddit does not cost a model inference.
        """
        key = f"adanos:seen:{dedupe_key}"
        return bool(await self._redis.set(key, "1", nx=True, ex=7 * 24 * 3600))

    async def close(self) -> None:
        if self._owns_redis:
            await self._redis.aclose()


class RawStreamConsumer:
    """Worker-side reader using a consumer group."""

    def __init__(
        self,
        consumer_name: str,
        redis: aioredis.Redis | None = None,
        group: str | None = None,
    ) -> None:
        settings = get_settings()
        self._cfg = settings.redis
        self._pipeline_cfg = settings.pipeline
        self._redis = redis or make_redis(self._cfg.url)
        self._owns_redis = redis is None
        self._group = group or self._cfg.consumer_group
        self._consumer = consumer_name
        self._stream = self._cfg.raw_stream

    async def ensure_group(self) -> None:
        """Create the group (and the stream) if this is a cold start."""
        try:
            await self._redis.xgroup_create(self._stream, self._group, id="0", mkstream=True)
            log.info("bus.group_created", stream=self._stream, group=self._group)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def read(self, count: int | None = None, block_ms: int | None = None) -> list[StreamMessage]:
        """Read new messages; falls back to reclaiming stale ones when idle."""
        count = count or self._pipeline_cfg.batch_size
        block_ms = self._pipeline_cfg.block_ms if block_ms is None else block_ms

        response = await self._redis.xreadgroup(
            groupname=self._group,
            consumername=self._consumer,
            streams={self._stream: ">"},
            count=count,
            block=block_ms,
        )
        messages = self._parse(response)
        if messages:
            return messages
        # Nothing new: pick up anything a dead worker left behind.
        return await self.claim_stale(count=count)

    async def claim_stale(self, count: int = 32) -> list[StreamMessage]:
        """Take over messages pending longer than `claim_idle_ms`."""
        try:
            _, entries, _ = await self._redis.xautoclaim(
                name=self._stream,
                groupname=self._group,
                consumername=self._consumer,
                min_idle_time=self._cfg.claim_idle_ms,
                start_id="0-0",
                count=count,
            )
        except ResponseError as exc:
            log.warning("bus.autoclaim_failed", error=str(exc))
            return []
        if not entries:
            return []
        log.info("bus.reclaimed", count=len(entries), consumer=self._consumer)
        return self._decode_entries(entries)

    def _parse(self, response: Any) -> list[StreamMessage]:
        if not response:
            return []
        out: list[StreamMessage] = []
        for _stream_name, entries in response:
            out.extend(self._decode_entries(entries))
        return out

    def _decode_entries(self, entries: Any) -> list[StreamMessage]:
        out: list[StreamMessage] = []
        for message_id, fields in entries:
            # XAUTOCLAIM can hand back tombstones for entries trimmed by MAXLEN.
            if not fields or _PAYLOAD not in fields:
                out.append(_tombstone(message_id))
                continue
            try:
                doc = RawDocument.model_validate_json(fields[_PAYLOAD])
            except Exception as exc:  # noqa: BLE001 - a bad payload must not stall the group
                log.error("bus.decode_failed", message_id=message_id, error=str(exc))
                out.append(_tombstone(message_id))
                continue
            out.append(
                StreamMessage(
                    message_id=message_id,
                    document=doc,
                    attempt=int(fields.get(_ATTEMPT, 1) or 1),
                )
            )
        return out

    async def ack(self, message_ids: list[str]) -> int:
        if not message_ids:
            return 0
        return int(await self._redis.xack(self._stream, self._group, *message_ids))

    async def dead_letter(self, message: StreamMessage, reason: str) -> None:
        """Park a message that keeps failing, then ack it so the group moves on."""
        payload = {
            "reason": reason,
            "attempt": str(message.attempt),
            "original_id": message.message_id,
        }
        if message.document is not None:
            payload[_PAYLOAD] = message.document.model_dump_json()
        await self._redis.xadd(self._cfg.dead_letter_stream, payload, maxlen=100_000, approximate=True)
        await self.ack([message.message_id])
        log.warning(
            "bus.dead_lettered",
            reason=reason,
            attempt=message.attempt,
            source=message.document.source if message.document else None,
        )

    async def retry(self, message: StreamMessage, reason: str) -> None:
        """Re-queue with an incremented attempt counter, or dead-letter at the cap."""
        if message.attempt >= self._pipeline_cfg.max_deliveries or message.document is None:
            await self.dead_letter(message, reason)
            return
        await self._redis.xadd(
            self._stream,
            {_PAYLOAD: message.document.model_dump_json(), _ATTEMPT: str(message.attempt + 1)},
            maxlen=self._cfg.maxlen,
            approximate=True,
        )
        await self.ack([message.message_id])

    async def depth(self) -> dict[str, int]:
        """Queue depth and lag, for metrics and backpressure decisions."""
        try:
            length = int(await self._redis.xlen(self._stream))
            groups = await self._redis.xinfo_groups(self._stream)
            pending = 0
            lag = 0
            for g in groups:
                if g.get("name") == self._group:
                    pending = int(g.get("pending", 0) or 0)
                    lag = int(g.get("lag") or 0)
            return {"length": length, "pending": pending, "lag": lag}
        except ResponseError:
            return {"length": 0, "pending": 0, "lag": 0}

    async def close(self) -> None:
        if self._owns_redis:
            await self._redis.aclose()


def _tombstone(message_id: str) -> StreamMessage:
    """A message with no usable payload. The worker acks these without processing."""
    return StreamMessage(message_id=message_id, document=None, attempt=0)

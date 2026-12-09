"""The processing worker: queue -> resolve -> score -> store.

This is where the four stages meet. It reads a batch off Redis Streams, resolves
tickers, scores the batch through the engine, weights each mention and writes
everything down, then acks. Ack-after-write is deliberate: a crash mid-batch
replays the batch rather than losing it, and every write is an idempotent upsert
so a replay is harmless.

Batching runs end to end. The transformer is the expensive component and its cost
is almost flat in batch size, so the whole batch is scored in one call rather
than per document. That single decision is most of the throughput.

Horizontal scaling is by consumer group: start more workers with distinct names
and Redis divides the stream between them.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import socket
import time
from dataclasses import dataclass, field

from adanos import db
from adanos.aggregation.weights import MentionWeigher
from adanos.aggregation.writer import MentionWriter
from adanos.bus.streams import RawStreamConsumer, StreamMessage, make_redis
from adanos.config import Settings, get_settings
from adanos.logging_setup import get_logger
from adanos.resolution.resolver import TickerResolver
from adanos.schemas import RawDocument, ScoredMention, TickerMatch
from adanos.sentiment.engine import SentimentEngine

log = get_logger("pipeline.worker")


@dataclass(slots=True)
class WorkerStats:
    batches: int = 0
    messages: int = 0
    documents: int = 0
    mentions: int = 0
    unmatched: int = 0
    failures: int = 0
    dead_lettered: int = 0
    total_seconds: float = 0.0
    score_seconds: float = 0.0
    write_seconds: float = 0.0
    resolve_seconds: float = 0.0
    by_source: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        docs = self.documents or 1
        return {
            "batches": self.batches,
            "messages": self.messages,
            "documents": self.documents,
            "mentions": self.mentions,
            "unmatched": self.unmatched,
            "failures": self.failures,
            "dead_lettered": self.dead_lettered,
            "docs_per_sec": round(self.documents / self.total_seconds, 1)
            if self.total_seconds
            else 0.0,
            "ms_per_doc": round(1000 * self.total_seconds / docs, 2),
            "ms_resolve": round(1000 * self.resolve_seconds / docs, 2),
            "ms_score": round(1000 * self.score_seconds / docs, 2),
            "ms_write": round(1000 * self.write_seconds / docs, 2),
            "by_source": dict(self.by_source),
        }


class PipelineWorker:
    """Drains the raw-document stream and writes scored mentions."""

    def __init__(self, name: str | None = None, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self.name = name or _default_worker_name()
        self._redis = make_redis(self._settings.redis.url)
        self._consumer = RawStreamConsumer(self.name, redis=self._redis)
        # Heavy components built once; the automaton and the models are shared
        # across every batch this worker handles.
        self._resolver = TickerResolver(cfg=self._settings.resolution)
        self._engine = SentimentEngine(self._settings.sentiment)
        self._weigher = MentionWeigher(self._settings.aggregation)
        self._writer = MentionWriter()
        self.stats = WorkerStats()
        self._shutdown = asyncio.Event()

    # ---------------------------------------------------------------- lifecycle

    async def start(self) -> None:
        await self._consumer.ensure_group()
        log.info(
            "worker.started",
            name=self.name,
            batch_size=self._settings.pipeline.batch_size,
            tickers=len(self._resolver.universe),
        )

    async def close(self) -> None:
        await self._consumer.close()
        with contextlib.suppress(Exception):
            await self._redis.aclose()
        await db.dispose_engine()

    def stop(self) -> None:
        log.info("worker.stop_requested", name=self.name)
        self._shutdown.set()

    # ---------------------------------------------------------------- main loop

    async def run(self) -> None:
        """Read and process until stopped."""
        await self.start()
        self._install_signal_handlers()
        stats_task = asyncio.create_task(self._report_stats(), name="worker-stats")
        try:
            while not self._shutdown.is_set():
                messages = await self._consumer.read()
                if not messages:
                    continue
                await self.process_batch(messages)
        finally:
            stats_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stats_task
            log.info("worker.stopped", name=self.name, **self.stats.as_dict())
            await self.close()

    async def process_batch(self, messages: list[StreamMessage]) -> int:
        """Resolve, score and store one batch. Returns mentions written."""
        started = time.perf_counter()
        self.stats.batches += 1
        self.stats.messages += len(messages)

        # Tombstones (trimmed or undecodable entries) only need an ack.
        tombstones = [m for m in messages if m.document is None]
        if tombstones:
            await self._consumer.ack([m.message_id for m in tombstones])

        live = [m for m in messages if m.document is not None]
        if not live:
            return 0

        try:
            mentions, matched_docs = await self._resolve_and_score(live)
        except Exception as exc:  # noqa: BLE001 - a bad batch must not stall the group
            self.stats.failures += 1
            log.error("worker.batch_failed", error=str(exc), size=len(live), exc_info=True)
            await self._retry_all(live, f"batch_failed: {exc}")
            return 0

        write_started = time.perf_counter()
        try:
            # Raw documents first: a mention with no document behind it cannot
            # be audited or re-scored.
            await self._writer.write_documents([m.document for m in live])  # type: ignore[misc]
            await self._writer.write_mentions(mentions)
        except Exception as exc:  # noqa: BLE001
            self.stats.failures += 1
            log.error("worker.write_failed", error=str(exc), mentions=len(mentions), exc_info=True)
            # Not acked: the batch will be redelivered and the upserts replayed.
            await self._retry_all(live, f"write_failed: {exc}")
            return 0
        self.stats.write_seconds += time.perf_counter() - write_started

        await self._consumer.ack([m.message_id for m in live])

        self.stats.documents += len(live)
        self.stats.mentions += len(mentions)
        self.stats.unmatched += len(live) - matched_docs
        for message in live:
            source = message.document.source.value  # type: ignore[union-attr]
            self.stats.by_source[source] = self.stats.by_source.get(source, 0) + 1
        self.stats.total_seconds += time.perf_counter() - started

        log.debug(
            "worker.batch_done",
            documents=len(live),
            matched=matched_docs,
            mentions=len(mentions),
            ms=round(1000 * (time.perf_counter() - started), 1),
        )
        return len(mentions)

    # ----------------------------------------------------------- stage plumbing

    async def _resolve_and_score(
        self, messages: list[StreamMessage]
    ) -> tuple[list[ScoredMention], int]:
        """Stage 2 then stage 3, batched, off the event loop.

        Both are CPU-bound and synchronous, so they run in a thread: a transformer
        forward pass on the event loop would block every other coroutine in the
        process, including the Redis reads.
        """
        documents = [m.document for m in messages if m.document is not None]

        resolve_started = time.perf_counter()
        resolved = await asyncio.to_thread(self._resolver.resolve_batch, documents)
        self.stats.resolve_seconds += time.perf_counter() - resolve_started

        if not resolved:
            return [], 0

        # Only documents with a ticker get scored. Most of the firehose mentions
        # nothing, and not scoring those is a large part of why this keeps up.
        score_started = time.perf_counter()
        scorable = [doc for doc, _ in resolved]
        scores = await asyncio.to_thread(self._engine.score_documents, scorable)
        self.stats.score_seconds += time.perf_counter() - score_started

        mentions: list[ScoredMention] = []
        for (doc, matches), score in zip(resolved, scores, strict=True):
            mentions.extend(self._build_mentions(doc, matches, score))

        return mentions, len(resolved)

    def _build_mentions(
        self,
        doc: RawDocument,
        matches: list[TickerMatch],
        score: object,
    ) -> list[ScoredMention]:
        """One ScoredMention per accepted ticker in the document.

        Every ticker in a document shares the document's sentiment. That is the
        right call for the common case ("NVDA and AMD both ripping") and wrong for
        a comparison ("long NVDA, short INTC"); per-ticker clause attribution is
        the natural next improvement to this stage, and the schema already
        supports it since the span is kept on the match.
        """
        content_hash = doc.content_hash()
        text = doc.full_text()
        out: list[ScoredMention] = []

        for match in matches:
            weight = self._weigher.weight(
                source=doc.source,
                engagement=doc.engagement,
                match_confidence=match.confidence,
                text_length=len(text),
                author=doc.author,
                kind=doc.kind.value,
            )
            out.append(
                ScoredMention(
                    source=doc.source,
                    kind=doc.kind,
                    source_id=doc.source_id,
                    ticker=match.ticker,
                    created_at=doc.created_at,
                    text=text,
                    url=doc.url,
                    author=doc.author,
                    channel=doc.channel,
                    match_method=match.method,
                    match_confidence=match.confidence,
                    context_score=match.context_score,
                    sentiment=score,  # type: ignore[arg-type]
                    engagement=doc.engagement,
                    weight=weight,
                    content_hash=content_hash,
                    meta={
                        "span": [match.span_start, match.span_end],
                        "matched_text": match.matched_text,
                        "context_keywords": match.context_keywords[:5],
                    },
                )
            )
        return out

    async def _retry_all(self, messages: list[StreamMessage], reason: str) -> None:
        """Re-queue a failed batch; `retry` dead-letters at the delivery cap."""
        cap = self._settings.pipeline.max_deliveries
        for message in messages:
            if message.attempt >= cap:
                self.stats.dead_lettered += 1
            await self._consumer.retry(message, reason)

    # -------------------------------------------------------------------- admin

    def _install_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self.stop)
            except NotImplementedError:
                pass  # Windows

    async def _report_stats(self, interval: float = 60.0) -> None:
        while not self._shutdown.is_set():
            try:
                await asyncio.wait_for(self._shutdown.wait(), timeout=interval)
                return
            except TimeoutError:
                pass
            depth = await self._consumer.depth()
            log.info(
                "worker.stats",
                name=self.name,
                **self.stats.as_dict(),
                queue=depth,
                resolver=self._resolver.stats.as_dict(),
                sentiment=self._engine.stats(),
            )


class RollupScheduler:
    """Runs the signal rollup on an interval, beside the workers."""

    def __init__(self, settings: Settings | None = None) -> None:
        from adanos.aggregation.aggregator import SignalAggregator

        self._settings = settings or get_settings()
        self._aggregator = SignalAggregator(self._settings.aggregation)
        self._shutdown = asyncio.Event()

    def stop(self) -> None:
        self._shutdown.set()

    async def run(self) -> None:
        interval = self._settings.aggregation.rollup_interval
        log.info("rollup.started", interval=interval, buckets=self._settings.aggregation.buckets)
        while not self._shutdown.is_set():
            try:
                written = await self._aggregator.rollup_all()
                log.info("rollup.done", **{k: v for k, v in written.items()})
            except Exception as exc:  # noqa: BLE001 - keep scheduling
                log.error("rollup.failed", error=str(exc), exc_info=True)
            try:
                await asyncio.wait_for(self._shutdown.wait(), timeout=interval)
                return
            except TimeoutError:
                continue


def _default_worker_name() -> str:
    """A name that is stable per container and unique per process."""
    return f"{socket.gethostname()}-{os.getpid()}"


async def run_workers(count: int = 1, with_rollup: bool = True) -> None:
    """Run `count` workers in one process, optionally with the rollup job.

    Several workers in one process share the loaded models, which is the cheaper
    way to use a multi-core box than running several processes each holding its
    own copy of RoBERTa.
    """
    workers = [PipelineWorker(name=f"{_default_worker_name()}-{i}") for i in range(count)]
    tasks = [asyncio.create_task(w.run(), name=f"worker-{i}") for i, w in enumerate(workers)]

    scheduler: RollupScheduler | None = None
    if with_rollup:
        scheduler = RollupScheduler()
        tasks.append(asyncio.create_task(scheduler.run(), name="rollup"))

    try:
        await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        for worker in workers:
            worker.stop()
        if scheduler is not None:
            scheduler.stop()
        raise

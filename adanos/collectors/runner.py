"""Supervisor for the collector fleet.

Builds the enabled collectors, runs each as its own task, and keeps the process
alive while any of them is working. A collector that raises out of its run loop
is restarted with backoff rather than taking the process down with it, because a
Reddit outage must not stop news ingestion.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
from datetime import UTC, datetime, timedelta

from adanos.bus.streams import RawStreamProducer, make_redis
from adanos.collectors.base import BaseCollector
from adanos.collectors.cursors import CursorStore
from adanos.collectors.news import NewsCollector
from adanos.collectors.polymarket import PolymarketCollector
from adanos.collectors.reddit import RedditCollector
from adanos.collectors.x import XCollector
from adanos.config import Settings, get_settings
from adanos.logging_setup import get_logger
from adanos.resolution.universe import TickerUniverse

log = get_logger("collectors.runner")

# A collector that keeps crashing is retried on this schedule, not instantly.
_RESTART_BACKOFF = (5, 15, 60, 300)


class CollectorRunner:
    """Owns the collector fleet and its shared Redis producer."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._redis = make_redis(self._settings.redis.url)
        self._producer = RawStreamProducer(redis=self._redis)
        self._cursors = CursorStore()
        self._collectors: list[BaseCollector] = []
        self._tasks: list[asyncio.Task[None]] = []
        self._shutdown = asyncio.Event()

    # -------------------------------------------------------------------- build

    def build(self, only: list[str] | None = None) -> list[BaseCollector]:
        """Instantiate the enabled collectors. `only` filters by source name."""
        s = self._settings
        wanted = {name.lower() for name in only} if only else None
        collectors: list[BaseCollector] = []

        def include(name: str, enabled: bool) -> bool:
            if wanted is not None:
                return name in wanted
            return enabled

        if include("reddit", s.reddit.enabled):
            collectors.append(RedditCollector(s.reddit, self._producer, self._cursors))
        if include("x", s.x.enabled):
            collector = XCollector(s.x, self._producer, self._cursors)
            # X is queried by cashtag, so it needs the ticker universe up front.
            universe = TickerUniverse.load(s.resolution.universe_file)
            collector.set_cashtags(universe.tickers())
            collectors.append(collector)
        if include("news", s.news.enabled):
            collectors.append(NewsCollector(s.news, self._producer, self._cursors))
        if include("polymarket", s.polymarket.enabled):
            collectors.append(PolymarketCollector(s.polymarket, self._producer, self._cursors))

        self._collectors = collectors
        log.info("runner.built", collectors=[c.source.value for c in collectors])
        return collectors

    # ---------------------------------------------------------------------- run

    async def run(self, only: list[str] | None = None) -> None:
        """Run every collector until the process is asked to stop."""
        if not self._collectors:
            self.build(only)
        if not self._collectors:
            log.warning("runner.nothing_enabled")
            return

        self._install_signal_handlers()
        self._tasks = [
            asyncio.create_task(self._supervise(c), name=f"collector-{c.source.value}")
            for c in self._collectors
        ]
        stats_task = asyncio.create_task(self._report_stats(), name="collector-stats")

        try:
            await self._shutdown.wait()
        finally:
            log.info("runner.shutting_down")
            for collector in self._collectors:
                collector.stop()
            stats_task.cancel()
            # Give the loops a moment to finish their current poll cleanly.
            _done, pending = await asyncio.wait(self._tasks, timeout=30)
            for task in pending:
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(*pending, stats_task, return_exceptions=True)
            await self.close()

    async def _supervise(self, collector: BaseCollector) -> None:
        """Run one collector, restarting it with backoff if it falls over."""
        attempt = 0
        while not self._shutdown.is_set() and not collector.stopping:
            try:
                await collector.run()
                # A clean return means it was told to stop.
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - restart, do not propagate
                delay = _RESTART_BACKOFF[min(attempt, len(_RESTART_BACKOFF) - 1)]
                attempt += 1
                log.error(
                    "runner.collector_crashed",
                    source=collector.source.value,
                    error=str(exc),
                    restart_in=delay,
                    attempt=attempt,
                    exc_info=True,
                )
                if await _wait_or_timeout(self._shutdown, delay):
                    return  # shutting down; do not restart

    async def _report_stats(self, interval: float = 60.0) -> None:
        """Periodic one-line summary per collector, for dashboards and alerts."""
        while True:
            if await _wait_or_timeout(self._shutdown, interval):
                return  # shutdown requested
            for collector in self._collectors:
                log.info("runner.stats", source=collector.source.value, **collector.stats.as_dict())
            log.info(
                "runner.bus",
                published=self._producer.published,
                deduped=self._producer.deduped,
            )

    # ----------------------------------------------------------------- backfill

    async def backfill(
        self,
        source: str,
        days: int = 7,
        channel: str | None = None,
        max_pages: int = 1000,
    ) -> int:
        """Run a one-off historical backfill for a single source."""
        self.build(only=[source])
        if not self._collectors:
            log.error("runner.backfill_unknown_source", source=source)
            return 0

        collector = self._collectors[0]
        until = datetime.now(UTC) - timedelta(days=days)
        log.info(
            "runner.backfill_started",
            source=source,
            until=until.isoformat(),
            channel=channel or "all",
        )
        await collector.setup()
        try:
            published = await collector.backfill(until, channel=channel, max_pages=max_pages)
        finally:
            await collector.teardown()
        log.info("runner.backfill_finished", source=source, published=published)
        await self.close()
        return published

    # -------------------------------------------------------------------- admin

    def _install_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self.stop)
            except NotImplementedError:
                # Windows: the default KeyboardInterrupt path handles SIGINT.
                pass

    def stop(self) -> None:
        log.info("runner.stop_requested")
        self._shutdown.set()

    async def close(self) -> None:
        await self._producer.close()
        with contextlib.suppress(Exception):
            await self._redis.aclose()

    @property
    def collectors(self) -> list[BaseCollector]:
        return self._collectors


async def _wait_or_timeout(event: asyncio.Event, timeout: float) -> bool:
    """Wait up to `timeout` for `event`. True if it was set, False on timeout."""
    try:
        await asyncio.wait_for(event.wait(), timeout=timeout)
        return True
    except TimeoutError:
        return False

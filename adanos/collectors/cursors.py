"""Cursor persistence for collectors.

Each (source, channel) pair owns a row recording:

  * `cursor`         - the source's own pagination token (reddit `after`, X `since_id`)
  * `last_seen_at`   - newest content timestamp already published
  * `backfill_until` - oldest point reached walking backwards
  * `backfill_done`  - set when a backfill reaches its target

Live polling reads forward from `last_seen_at`; a backfill walks backwards from
`backfill_until`. Keeping the two watermarks apart is what lets a backfill run
beside live ingestion without either resetting the other.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from adanos import db
from adanos.logging_setup import get_logger

log = get_logger(__name__)


@dataclass(slots=True)
class Cursor:
    source: str
    channel: str = ""
    cursor: str | None = None
    last_seen_at: datetime | None = None
    backfill_until: datetime | None = None
    backfill_done: bool = False
    items_seen: int = 0

    def is_new(self, created_at: datetime) -> bool:
        """True when this timestamp is past the live watermark."""
        if self.last_seen_at is None:
            return True
        return created_at > self.last_seen_at


class CursorStore:
    """Reads and writes collector watermarks in Postgres.

    Values are cached in memory so a polling loop does not query on every tick;
    `save` writes through, keeping the cache and the row in step.
    """

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], Cursor] = {}

    async def load(self, source: str, channel: str = "") -> Cursor:
        key = (source, channel)
        if key in self._cache:
            return self._cache[key]

        row = await db.fetch_one(
            """
            SELECT source, channel, cursor, last_seen_at, backfill_until,
                   backfill_done, items_seen
            FROM collector_cursors
            WHERE source = :source AND channel = :channel
            """,
            {"source": source, "channel": channel},
        )
        cur = (
            Cursor(
                source=row["source"],
                channel=row["channel"],
                cursor=row["cursor"],
                last_seen_at=_as_utc(row["last_seen_at"]),
                backfill_until=_as_utc(row["backfill_until"]),
                backfill_done=bool(row["backfill_done"]),
                items_seen=int(row["items_seen"] or 0),
            )
            if row
            else Cursor(source=source, channel=channel)
        )
        self._cache[key] = cur
        return cur

    async def save(self, cur: Cursor, error: str | None = None) -> None:
        """Upsert the row. `last_seen_at` only ever moves forward."""
        await db.execute(
            """
            INSERT INTO collector_cursors
                (source, channel, cursor, last_seen_at, backfill_until,
                 backfill_done, items_seen, last_error, last_run_at, updated_at)
            VALUES
                (:source, :channel, :cursor, :last_seen_at, :backfill_until,
                 :backfill_done, :items_seen, :last_error, now(), now())
            ON CONFLICT (source, channel) DO UPDATE SET
                cursor         = EXCLUDED.cursor,
                -- GREATEST guards against a stale page dragging the watermark back.
                last_seen_at   = GREATEST(
                                     COALESCE(collector_cursors.last_seen_at, EXCLUDED.last_seen_at),
                                     COALESCE(EXCLUDED.last_seen_at, collector_cursors.last_seen_at)
                                 ),
                backfill_until = LEAST(
                                     COALESCE(collector_cursors.backfill_until, EXCLUDED.backfill_until),
                                     COALESCE(EXCLUDED.backfill_until, collector_cursors.backfill_until)
                                 ),
                backfill_done  = EXCLUDED.backfill_done,
                items_seen     = EXCLUDED.items_seen,
                last_error     = EXCLUDED.last_error,
                last_run_at    = now(),
                updated_at     = now()
            """,
            {
                "source": cur.source,
                "channel": cur.channel,
                "cursor": cur.cursor,
                "last_seen_at": cur.last_seen_at,
                "backfill_until": cur.backfill_until,
                "backfill_done": cur.backfill_done,
                "items_seen": cur.items_seen,
                "last_error": error,
            },
        )
        self._cache[(cur.source, cur.channel)] = cur

    async def advance(
        self,
        cur: Cursor,
        *,
        newest: datetime | None = None,
        token: str | None = None,
        count: int = 0,
    ) -> None:
        """Move the live watermark forward after a successful page."""
        if newest is not None:
            newest = _as_utc(newest)
            if cur.last_seen_at is None or newest > cur.last_seen_at:
                cur.last_seen_at = newest
        if token is not None:
            cur.cursor = token
        cur.items_seen += count
        await self.save(cur)

    async def retreat(self, cur: Cursor, oldest: datetime, *, count: int = 0) -> None:
        """Move the backfill watermark backwards after a successful page."""
        oldest = _as_utc(oldest)
        if cur.backfill_until is None or oldest < cur.backfill_until:
            cur.backfill_until = oldest
        cur.items_seen += count
        await self.save(cur)

    async def mark_backfill_done(self, cur: Cursor) -> None:
        cur.backfill_done = True
        await self.save(cur)
        log.info(
            "cursor.backfill_done",
            source=cur.source,
            channel=cur.channel,
            reached=cur.backfill_until.isoformat() if cur.backfill_until else None,
        )

    async def record_error(self, cur: Cursor, error: str) -> None:
        await self.save(cur, error=error[:500])

    async def reset(self, source: str, channel: str = "") -> None:
        """Clear a watermark so the next run starts from scratch."""
        await db.execute(
            "DELETE FROM collector_cursors WHERE source = :source AND channel = :channel",
            {"source": source, "channel": channel},
        )
        self._cache.pop((source, channel), None)
        log.info("cursor.reset", source=source, channel=channel)

    def invalidate(self) -> None:
        self._cache.clear()


class InMemoryCursorStore(CursorStore):
    """Cursor store with no database behind it, for tests and dry runs."""

    async def load(self, source: str, channel: str = "") -> Cursor:
        key = (source, channel)
        if key not in self._cache:
            self._cache[key] = Cursor(source=source, channel=channel)
        return self._cache[key]

    async def save(self, cur: Cursor, error: str | None = None) -> None:
        self._cache[(cur.source, cur.channel)] = cur

    async def reset(self, source: str, channel: str = "") -> None:
        self._cache.pop((source, channel), None)


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)

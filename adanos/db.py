"""Async Postgres access.

Deliberately thin: raw SQL through SQLAlchemy's async engine rather than an ORM.
The hot paths here are bulk upserts and time-bucketed aggregates, both of which
are clearer and faster written as SQL.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine

from adanos.config import get_settings
from adanos.logging_setup import get_logger

log = get_logger(__name__)

_engine: AsyncEngine | None = None


def get_engine() -> AsyncEngine:
    """Lazily build the process-wide engine."""
    global _engine
    if _engine is None:
        cfg = get_settings().database
        _engine = create_async_engine(
            cfg.dsn,
            pool_size=cfg.pool_size,
            max_overflow=cfg.max_overflow,
            pool_pre_ping=True,
            echo=cfg.echo,
            # asyncpg caches prepared statements; pgbouncer in txn mode hates that.
            connect_args={"statement_cache_size": 0}
            if "asyncpg" in cfg.dsn
            else {},
        )
        log.info("db.engine_created", dsn=_redact(cfg.dsn), pool_size=cfg.pool_size)
    return _engine


async def dispose_engine() -> None:
    global _engine
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        log.info("db.engine_disposed")


def _redact(dsn: str) -> str:
    if "@" not in dsn:
        return dsn
    scheme, rest = dsn.split("://", 1)
    _, host = rest.rsplit("@", 1)
    return f"{scheme}://***@{host}"


@asynccontextmanager
async def connection() -> AsyncIterator[AsyncConnection]:
    """A connection in an explicit transaction, committed on clean exit."""
    engine = get_engine()
    async with engine.begin() as conn:
        yield conn


async def fetch_all(sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    engine = get_engine()
    async with engine.connect() as conn:
        result = await conn.execute(text(sql), params or {})
        return [dict(row) for row in result.mappings()]


async def fetch_one(sql: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
    rows = await fetch_all(sql, params)
    return rows[0] if rows else None


async def execute(sql: str, params: dict[str, Any] | Sequence[dict[str, Any]] | None = None) -> int:
    """Run a statement (or the same statement over many parameter sets)."""
    async with connection() as conn:
        result = await conn.execute(text(sql), params or {})
        return result.rowcount or 0


async def healthcheck() -> bool:
    try:
        async with get_engine().connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:  # noqa: BLE001 - health probes must not raise
        log.warning("db.healthcheck_failed", error=str(exc))
        return False


def jsonb(value: Any) -> str:
    """Serialise a dict for a JSONB bind parameter."""
    return json.dumps(value or {}, default=str, separators=(",", ":"))


async def apply_migrations(sql_dir: str | Path = "sql") -> list[str]:
    """Run every .sql file in order. Statements are idempotent by construction.

    TimescaleDB-specific statements are tolerated when the extension is absent,
    so a plain Postgres works for local development.
    """
    directory = Path(sql_dir)
    files = sorted(directory.glob("*.sql"))
    applied: list[str] = []
    engine = get_engine()

    for path in files:
        script = path.read_text(encoding="utf-8")
        statements = _split_statements(script)
        for stmt in statements:
            try:
                async with engine.begin() as conn:
                    await conn.execute(text(stmt))
            except Exception as exc:  # noqa: BLE001
                if _is_optional_timescale(stmt):
                    log.warning(
                        "db.migration_skipped",
                        file=path.name,
                        reason="timescaledb unavailable",
                        error=str(exc).splitlines()[0],
                    )
                    continue
                log.error("db.migration_failed", file=path.name, statement=stmt[:120])
                raise
        applied.append(path.name)
        log.info("db.migration_applied", file=path.name, statements=len(statements))
    return applied


_TIMESCALE_MARKERS = (
    "create_hypertable",
    "add_retention_policy",
    "add_continuous_aggregate_policy",
    "timescaledb.continuous",
    "create extension if not exists timescaledb",
)


def _is_optional_timescale(stmt: str) -> bool:
    low = stmt.lower()
    return any(marker in low for marker in _TIMESCALE_MARKERS)


def _split_statements(script: str) -> list[str]:
    """Split on semicolons at statement level, ignoring those inside strings."""
    statements: list[str] = []
    buf: list[str] = []
    in_single = False
    in_line_comment = False
    i = 0
    while i < len(script):
        ch = script[i]
        nxt = script[i + 1] if i + 1 < len(script) else ""

        if in_line_comment:
            buf.append(ch)
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue

        if not in_single and ch == "-" and nxt == "-":
            in_line_comment = True
            buf.append(ch)
            i += 1
            continue

        if ch == "'":
            # '' inside a string is an escaped quote.
            if in_single and nxt == "'":
                buf.append("''")
                i += 2
                continue
            in_single = not in_single

        if ch == ";" and not in_single:
            stmt = "".join(buf).strip()
            if _meaningful(stmt):
                statements.append(stmt)
            buf = []
            i += 1
            continue

        buf.append(ch)
        i += 1

    tail = "".join(buf).strip()
    if _meaningful(tail):
        statements.append(tail)
    return statements


def _meaningful(stmt: str) -> bool:
    """False for blank fragments and comment-only blocks."""
    for line in stmt.splitlines():
        s = line.strip()
        if s and not s.startswith("--"):
            return True
    return False

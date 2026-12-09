"""Rolling mentions up into one sentiment signal per ticker.

The read path has two tiers and the API uses both:

  * **Precomputed signals.** A rollup job writes the `signals` table on an
    interval, one row per (ticker, bucket, bucket_start). Reading a signal is
    then a single indexed row fetch, which is what keeps the API fast under load.
  * **Live query.** For a window that has not been rolled up yet — the current
    5-minute bucket — the aggregate is computed straight off `mentions`. Costlier,
    but bounded by the window, and it means the newest number is never stale.

The weighted mean is `sum(sentiment * weight * decay) / sum(weight * decay)`.
Decay is applied here rather than at write time because its effect depends on
the window being asked for: in a 1-day window a two-hour-old post should still
count, in a 5-minute window it should not be there at all.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from adanos import db
from adanos.config import AggregationConfig, get_settings
from adanos.logging_setup import get_logger
from adanos.schemas import SignalPoint

log = get_logger(__name__)

# Bucket name -> (interval for time_bucket, timedelta for the lookback window).
BUCKETS: dict[str, tuple[str, timedelta]] = {
    "5m": ("5 minutes", timedelta(minutes=5)),
    "15m": ("15 minutes", timedelta(minutes=15)),
    "1h": ("1 hour", timedelta(hours=1)),
    "4h": ("4 hours", timedelta(hours=4)),
    "1d": ("1 day", timedelta(days=1)),
    "7d": ("7 days", timedelta(days=7)),
}


class SignalAggregator:
    """Computes and stores per-ticker sentiment signals."""

    def __init__(self, cfg: AggregationConfig | None = None) -> None:
        self._cfg = cfg or get_settings().aggregation

    # -------------------------------------------------------------- live reads

    async def live_signal(
        self,
        ticker: str,
        window: str = "1h",
        *,
        apply_decay: bool = True,
    ) -> SignalPoint | None:
        """Aggregate a ticker's mentions over the trailing window, now.

        This is the authoritative number when the rollup has not caught up.
        """
        signals = await self.live_signals([ticker], window, apply_decay=apply_decay)
        return signals.get(ticker.upper())

    async def live_signals(
        self,
        tickers: list[str],
        window: str = "1h",
        *,
        apply_decay: bool = True,
    ) -> dict[str, SignalPoint]:
        """Aggregate several tickers in one query.

        One query for N tickers rather than N queries is the difference between
        a watchlist endpoint that is usable and one that is not.
        """
        if not tickers:
            return {}
        # The live path windows rather than buckets, so only the lookback is used.
        _interval, lookback = self._resolve_window(window)
        symbols = [t.upper() for t in tickers]
        since = datetime.now(UTC) - lookback

        # Decay is computed in SQL so only aggregates cross the wire, not rows.
        decay_expr = (
            "POWER(2, -(EXTRACT(EPOCH FROM (now() - created_at)) / 60.0) / :half_life)"
            if apply_decay and self._cfg.half_life_minutes > 0
            else "1.0"
        )

        rows = await db.fetch_all(
            f"""
            WITH weighted AS (
                SELECT
                    ticker,
                    source,
                    sentiment,
                    weight * ({decay_expr}) AS w
                FROM mentions
                WHERE ticker = ANY(:tickers)
                  AND created_at >= :since
            ),
            per_source AS (
                SELECT ticker, source,
                       SUM(sentiment * w) AS num,
                       SUM(w)             AS den,
                       COUNT(*)           AS n
                FROM weighted
                GROUP BY ticker, source
            ),
            totals AS (
                SELECT
                    ticker,
                    SUM(num)                                   AS num,
                    SUM(den)                                   AS den,
                    SUM(n)                                     AS mentions,
                    MAX(den)                                   AS top_source_weight
                FROM per_source
                GROUP BY ticker
            ),
            labels AS (
                SELECT
                    ticker,
                    AVG(sentiment)                                  AS raw_sentiment,
                    COUNT(*) FILTER (WHERE sentiment >  :band)      AS bullish,
                    COUNT(*) FILTER (WHERE sentiment < -:band)      AS bearish,
                    COUNT(*) FILTER (WHERE sentiment BETWEEN -:band AND :band) AS neutral
                FROM mentions
                WHERE ticker = ANY(:tickers) AND created_at >= :since
                GROUP BY ticker
            )
            SELECT
                t.ticker,
                CASE WHEN t.den > 0 THEN t.num / t.den ELSE 0 END AS sentiment,
                l.raw_sentiment,
                t.mentions,
                t.den AS weight_sum,
                l.bullish, l.bearish, l.neutral,
                CASE WHEN t.den > 0 THEN t.top_source_weight / t.den ELSE 0 END AS concentration,
                (
                    SELECT jsonb_object_agg(
                               ps.source,
                               CASE WHEN ps.den > 0 THEN ps.num / ps.den ELSE 0 END
                           )
                    FROM per_source ps WHERE ps.ticker = t.ticker
                ) AS by_source,
                (
                    SELECT jsonb_object_agg(ps.source, ps.n)
                    FROM per_source ps WHERE ps.ticker = t.ticker
                ) AS mentions_by_source
            FROM totals t
            JOIN labels l ON l.ticker = t.ticker
            """,
            {
                "tickers": symbols,
                "since": since,
                "band": get_settings().sentiment.neutral_band,
                "half_life": self._cfg.half_life_minutes,
            },
        )

        bucket_start = _floor_to(datetime.now(UTC), lookback)
        out: dict[str, SignalPoint] = {}
        for row in rows:
            out[row["ticker"]] = SignalPoint(
                ticker=row["ticker"],
                bucket_start=bucket_start,
                bucket=window,
                sentiment=_clamp(row["sentiment"]),
                raw_sentiment=_clamp(row["raw_sentiment"]),
                mentions=int(row["mentions"] or 0),
                weight_sum=float(row["weight_sum"] or 0.0),
                bullish=int(row["bullish"] or 0),
                bearish=int(row["bearish"] or 0),
                neutral=int(row["neutral"] or 0),
                by_source={k: _clamp(v) for k, v in (row["by_source"] or {}).items()},
                mentions_by_source={k: int(v) for k, v in (row["mentions_by_source"] or {}).items()},
                concentration=float(row["concentration"] or 0.0),
            )
        return out

    # ------------------------------------------------------------------ history

    async def history(
        self,
        ticker: str,
        bucket: str = "1h",
        points: int = 48,
    ) -> list[SignalPoint]:
        """A time series for charting, newest last.

        Read from `signals` when the rollup has written it, computed from
        `mentions` otherwise, so a cold `signals` table still serves history.
        """
        interval, _ = self._resolve_window(bucket)
        stored = await db.fetch_all(
            """
            SELECT ticker, bucket, bucket_start, sentiment, raw_sentiment, mentions,
                   weight_sum, bullish, bearish, neutral, by_source,
                   mentions_by_source, concentration
            FROM signals
            WHERE ticker = :ticker AND bucket = :bucket
            ORDER BY bucket_start DESC
            LIMIT :points
            """,
            {"ticker": ticker.upper(), "bucket": bucket, "points": points},
        )
        if stored:
            return [_row_to_point(row) for row in reversed(stored)]

        return await self._history_from_mentions(ticker, bucket, interval, points)

    async def _history_from_mentions(
        self, ticker: str, bucket: str, interval: str, points: int
    ) -> list[SignalPoint]:
        rows = await db.fetch_all(
            f"""
            SELECT
                time_bucket(INTERVAL '{interval}', created_at) AS bucket_start,
                SUM(sentiment * weight) / NULLIF(SUM(weight), 0) AS sentiment,
                AVG(sentiment)                                   AS raw_sentiment,
                COUNT(*)                                         AS mentions,
                SUM(weight)                                      AS weight_sum,
                COUNT(*) FILTER (WHERE sentiment >  :band)       AS bullish,
                COUNT(*) FILTER (WHERE sentiment < -:band)       AS bearish,
                COUNT(*) FILTER (WHERE sentiment BETWEEN -:band AND :band) AS neutral
            FROM mentions
            WHERE ticker = :ticker AND created_at >= now() - (INTERVAL '{interval}' * :points)
            GROUP BY bucket_start
            ORDER BY bucket_start
            """,
            {
                "ticker": ticker.upper(),
                "points": points,
                "band": get_settings().sentiment.neutral_band,
            },
        )
        return [
            SignalPoint(
                ticker=ticker.upper(),
                bucket_start=row["bucket_start"],
                bucket=bucket,
                sentiment=_clamp(row["sentiment"]),
                raw_sentiment=_clamp(row["raw_sentiment"]),
                mentions=int(row["mentions"] or 0),
                weight_sum=float(row["weight_sum"] or 0.0),
                bullish=int(row["bullish"] or 0),
                bearish=int(row["bearish"] or 0),
                neutral=int(row["neutral"] or 0),
            )
            for row in rows
        ]

    # ------------------------------------------------------------------- rollup

    async def rollup(self, bucket: str = "5m", lookback_buckets: int = 4) -> int:
        """Recompute and store signals for the recent buckets.

        Recent buckets are recomputed rather than written once, because mentions
        keep arriving for a bucket after it closes: a Reddit post's engagement
        rises for hours, and backfills land in the past by definition.
        """
        interval, _ = self._resolve_window(bucket)
        rowcount = await db.execute(
            f"""
            INSERT INTO signals
                (ticker, bucket, bucket_start, sentiment, raw_sentiment, mentions,
                 weight_sum, bullish, bearish, neutral, by_source,
                 mentions_by_source, concentration, updated_at)
            WITH per_source AS (
                SELECT
                    ticker,
                    source,
                    time_bucket(INTERVAL '{interval}', created_at) AS bucket_start,
                    SUM(sentiment * weight) AS num,
                    SUM(weight)             AS den,
                    COUNT(*)                AS n
                FROM mentions
                WHERE created_at >= now() - (INTERVAL '{interval}' * :lookback)
                GROUP BY ticker, source, bucket_start
            ),
            totals AS (
                SELECT
                    ticker, bucket_start,
                    SUM(num) AS num,
                    SUM(den) AS den,
                    SUM(n)   AS mentions,
                    MAX(den) AS top_source_weight,
                    jsonb_object_agg(source, CASE WHEN den > 0 THEN num / den ELSE 0 END) AS by_source,
                    jsonb_object_agg(source, n) AS mentions_by_source
                FROM per_source
                GROUP BY ticker, bucket_start
            ),
            labels AS (
                SELECT
                    ticker,
                    time_bucket(INTERVAL '{interval}', created_at) AS bucket_start,
                    AVG(sentiment)                             AS raw_sentiment,
                    COUNT(*) FILTER (WHERE sentiment >  :band) AS bullish,
                    COUNT(*) FILTER (WHERE sentiment < -:band) AS bearish,
                    COUNT(*) FILTER (WHERE sentiment BETWEEN -:band AND :band) AS neutral
                FROM mentions
                WHERE created_at >= now() - (INTERVAL '{interval}' * :lookback)
                GROUP BY ticker, bucket_start
            )
            SELECT
                t.ticker,
                :bucket,
                t.bucket_start,
                CASE WHEN t.den > 0 THEN t.num / t.den ELSE 0 END,
                l.raw_sentiment,
                t.mentions,
                t.den,
                l.bullish, l.bearish, l.neutral,
                t.by_source,
                t.mentions_by_source,
                CASE WHEN t.den > 0 THEN t.top_source_weight / t.den ELSE 0 END
            FROM totals t
            JOIN labels l
              ON l.ticker = t.ticker AND l.bucket_start = t.bucket_start
            WHERE t.mentions >= :min_mentions
            ON CONFLICT (ticker, bucket, bucket_start) DO UPDATE SET
                sentiment          = EXCLUDED.sentiment,
                raw_sentiment      = EXCLUDED.raw_sentiment,
                mentions           = EXCLUDED.mentions,
                weight_sum         = EXCLUDED.weight_sum,
                bullish            = EXCLUDED.bullish,
                bearish            = EXCLUDED.bearish,
                neutral            = EXCLUDED.neutral,
                by_source          = EXCLUDED.by_source,
                mentions_by_source = EXCLUDED.mentions_by_source,
                concentration      = EXCLUDED.concentration,
                updated_at         = now()
            """,
            {
                "bucket": bucket,
                "lookback": lookback_buckets,
                "band": get_settings().sentiment.neutral_band,
                "min_mentions": self._cfg.min_mentions_for_signal,
            },
        )
        log.info("aggregator.rollup", bucket=bucket, rows=rowcount)
        return rowcount

    async def rollup_all(self) -> dict[str, int]:
        """Roll up every configured bucket."""
        return {bucket: await self.rollup(bucket) for bucket in self._cfg.buckets}

    # ------------------------------------------------------------------ ranking

    async def top_movers(
        self,
        window: str = "1h",
        limit: int = 20,
        min_mentions: int | None = None,
        direction: str = "both",
    ) -> list[SignalPoint]:
        """The tickers people are most positive or negative about right now.

        Ordered by |sentiment| * log(mentions), so a strongly-held view backed by
        volume outranks both a lone extreme post and a busy but ambivalent ticker.
        """
        _, lookback = self._resolve_window(window)
        floor = min_mentions if min_mentions is not None else self._cfg.min_mentions_for_signal

        order = {
            "bullish": "sentiment DESC",
            "bearish": "sentiment ASC",
        }.get(direction, "ABS(sentiment) * LN(1 + mentions) DESC")

        rows = await db.fetch_all(
            f"""
            WITH agg AS (
                SELECT
                    ticker,
                    SUM(sentiment * weight) / NULLIF(SUM(weight), 0) AS sentiment,
                    AVG(sentiment)                                   AS raw_sentiment,
                    COUNT(*)                                         AS mentions,
                    SUM(weight)                                      AS weight_sum,
                    COUNT(*) FILTER (WHERE sentiment >  :band)       AS bullish,
                    COUNT(*) FILTER (WHERE sentiment < -:band)       AS bearish,
                    COUNT(*) FILTER (WHERE sentiment BETWEEN -:band AND :band) AS neutral
                FROM mentions
                WHERE created_at >= :since
                GROUP BY ticker
                HAVING COUNT(*) >= :min_mentions
            )
            SELECT * FROM agg ORDER BY {order} LIMIT :limit
            """,
            {
                "since": datetime.now(UTC) - lookback,
                "band": get_settings().sentiment.neutral_band,
                "min_mentions": floor,
                "limit": limit,
            },
        )
        bucket_start = _floor_to(datetime.now(UTC), lookback)
        return [
            SignalPoint(
                ticker=row["ticker"],
                bucket_start=bucket_start,
                bucket=window,
                sentiment=_clamp(row["sentiment"]),
                raw_sentiment=_clamp(row["raw_sentiment"]),
                mentions=int(row["mentions"] or 0),
                weight_sum=float(row["weight_sum"] or 0.0),
                bullish=int(row["bullish"] or 0),
                bearish=int(row["bearish"] or 0),
                neutral=int(row["neutral"] or 0),
            )
            for row in rows
        ]

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _resolve_window(window: str) -> tuple[str, timedelta]:
        try:
            return BUCKETS[window]
        except KeyError as exc:
            raise ValueError(
                f"unknown window {window!r}; expected one of {sorted(BUCKETS)}"
            ) from exc


def _clamp(value: object, low: float = -1.0, high: float = 1.0) -> float:
    if value is None:
        return 0.0
    try:
        return max(low, min(high, float(value)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def _floor_to(moment: datetime, span: timedelta) -> datetime:
    """Round a timestamp down to a multiple of `span` since the epoch."""
    seconds = int(span.total_seconds()) or 1
    epoch_seconds = int(moment.timestamp())
    return datetime.fromtimestamp(epoch_seconds - (epoch_seconds % seconds), tz=UTC)


def _row_to_point(row: dict[str, object]) -> SignalPoint:
    return SignalPoint(
        ticker=str(row["ticker"]),
        bucket_start=row["bucket_start"],  # type: ignore[arg-type]
        bucket=str(row["bucket"]),
        sentiment=_clamp(row["sentiment"]),
        raw_sentiment=_clamp(row["raw_sentiment"]),
        mentions=int(row["mentions"] or 0),  # type: ignore[arg-type]
        weight_sum=float(row["weight_sum"] or 0.0),  # type: ignore[arg-type]
        bullish=int(row["bullish"] or 0),  # type: ignore[arg-type]
        bearish=int(row["bearish"] or 0),  # type: ignore[arg-type]
        neutral=int(row["neutral"] or 0),  # type: ignore[arg-type]
        by_source={k: _clamp(v) for k, v in (row.get("by_source") or {}).items()},  # type: ignore[union-attr]
        mentions_by_source={
            k: int(v) for k, v in (row.get("mentions_by_source") or {}).items()  # type: ignore[union-attr]
        },
        concentration=float(row["concentration"] or 0.0),  # type: ignore[arg-type]
    )

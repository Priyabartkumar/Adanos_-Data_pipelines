"""The FastAPI app. The pipeline's whole purpose is the `/sentiment/{ticker}` route.

Design notes that matter for latency:

  * **Cache first.** Every read endpoint goes through a short-TTL Redis cache.
    A cache hit never touches Postgres.
  * **Precomputed where possible, live where necessary.** The aggregator reads
    the `signals` table when a bucket has been rolled up and falls back to a
    bounded live query otherwise, so the newest number is always available.
  * **Batch endpoint.** A dashboard asking for 50 tickers does it in one request
    and one query, not 50 of each.

The aggregator, cache and ticker universe are built once during startup and held
on `app.state`, because loading the universe per request would dominate the
response time.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from adanos import __version__, db
from adanos.aggregation.aggregator import BUCKETS, SignalAggregator
from adanos.api.cache import ResponseCache
from adanos.api.models import (
    BatchSentimentResponse,
    HealthResponse,
    HistoryPoint,
    HistoryResponse,
    MentionItem,
    MentionsResponse,
    MoverItem,
    MoversResponse,
    SentimentResponse,
    StatsResponse,
    TickerInfo,
)
from adanos.bus.streams import RawStreamConsumer
from adanos.config import get_settings
from adanos.logging_setup import get_logger, setup_logging
from adanos.resolution.universe import TickerUniverse

log = get_logger("api")

WINDOWS = sorted(BUCKETS)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build the expensive objects once, tear them down on shutdown."""
    setup_logging()
    settings = get_settings()

    app.state.settings = settings
    app.state.aggregator = SignalAggregator(settings.aggregation)
    app.state.cache = ResponseCache()
    await app.state.cache.connect()

    # The universe is loaded from the database in production and from the CSV
    # when the table has not been provisioned yet.
    try:
        app.state.universe = await TickerUniverse.load_from_db()
    except Exception as exc:  # noqa: BLE001 - the API must start regardless
        log.warning("api.universe_db_failed", error=str(exc), fallback="csv")
        app.state.universe = TickerUniverse.load(settings.resolution.universe_file)

    log.info("api.started", version=__version__, tickers=len(app.state.universe))
    try:
        yield
    finally:
        await app.state.cache.close()
        await db.dispose_engine()
        log.info("api.stopped")


app = FastAPI(
    title="Adanos Sentiment API",
    description="One sentiment signal per ticker, from Reddit, X, news and Polymarket.",
    version=__version__,
    lifespan=lifespan,
)

_cors_origins = get_settings().api.cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["GET"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ dependencies


def get_aggregator(request: Request) -> SignalAggregator:
    return request.app.state.aggregator


def get_cache(request: Request) -> ResponseCache:
    return request.app.state.cache


def get_universe(request: Request) -> TickerUniverse:
    return request.app.state.universe


Aggregator = Annotated[SignalAggregator, Depends(get_aggregator)]
Cache = Annotated[ResponseCache, Depends(get_cache)]
Universe = Annotated[TickerUniverse, Depends(get_universe)]

WindowQuery = Annotated[
    str,
    Query(description=f"Aggregation window. One of {WINDOWS}."),
]


# ------------------------------------------------------------------ the endpoint


@app.get("/sentiment/{ticker}", response_model=SentimentResponse, tags=["sentiment"])
async def get_sentiment(
    aggregator: Aggregator,
    cache: Cache,
    universe: Universe,
    ticker: Annotated[str, Path(description="Ticker symbol, e.g. AAPL.")],
    window: WindowQuery = "1h",
) -> SentimentResponse:
    """The current sentiment signal for one ticker."""
    symbol = _validate_ticker(ticker, universe)
    _validate_window(window)
    cfg = get_settings()

    cached = await cache.get_json(cache.key("sentiment", ticker=symbol, window=window))
    if cached is not None:
        return SentimentResponse.model_validate(cached)

    point = await aggregator.live_signal(symbol, window)
    response = (
        SentimentResponse.from_signal(
            point,
            neutral_band=cfg.sentiment.neutral_band,
            min_mentions=cfg.aggregation.min_mentions_for_signal,
        )
        if point is not None
        else SentimentResponse.empty(symbol, window, datetime.now(UTC))
    )

    await cache.set_json(
        cache.key("sentiment", ticker=symbol, window=window),
        response.model_dump(mode="json"),
    )
    return response


@app.get("/sentiment", response_model=BatchSentimentResponse, tags=["sentiment"])
async def get_sentiment_batch(
    aggregator: Aggregator,
    cache: Cache,
    universe: Universe,
    tickers: Annotated[str, Query(description="Comma-separated symbols, e.g. AAPL,NVDA,TSLA.")],
    window: WindowQuery = "1h",
) -> BatchSentimentResponse:
    """Signals for several tickers in one request.

    One database query covers the whole list, which is what makes a watchlist
    refresh cheap enough to poll.
    """
    _validate_window(window)
    cfg = get_settings()
    symbols = _parse_ticker_list(tickers, universe, cfg.api.max_tickers_per_request)

    key = cache.key("sentiment_batch", tickers=sorted(symbols), window=window)
    cached = await cache.get_json(key)
    if cached is not None:
        return BatchSentimentResponse.model_validate(cached)

    points = await aggregator.live_signals(symbols, window)
    now = datetime.now(UTC)

    signals = {
        symbol: SentimentResponse.from_signal(
            points[symbol],
            neutral_band=cfg.sentiment.neutral_band,
            min_mentions=cfg.aggregation.min_mentions_for_signal,
        )
        for symbol in symbols
        if symbol in points
    }
    missing = [s for s in symbols if s not in points]

    response = BatchSentimentResponse(
        window=window, as_of=now, signals=signals, missing=missing
    )
    await cache.set_json(key, response.model_dump(mode="json"))
    return response


@app.get("/sentiment/{ticker}/history", response_model=HistoryResponse, tags=["sentiment"])
async def get_history(
    aggregator: Aggregator,
    cache: Cache,
    universe: Universe,
    ticker: Annotated[str, Path(description="Ticker symbol.")],
    bucket: WindowQuery = "1h",
    points: Annotated[int, Query(ge=1, le=500, description="Number of buckets.")] = 48,
) -> HistoryResponse:
    """A sentiment time series for charting."""
    symbol = _validate_ticker(ticker, universe)
    _validate_window(bucket)

    key = cache.key("history", ticker=symbol, bucket=bucket, points=points)
    cached = await cache.get_json(key)
    if cached is not None:
        return HistoryResponse.model_validate(cached)

    series = await aggregator.history(symbol, bucket, points)
    response = HistoryResponse(
        ticker=symbol,
        bucket=bucket,
        points=[
            HistoryPoint(
                bucket_start=p.bucket_start,
                sentiment=round(p.sentiment, 4),
                raw_sentiment=round(p.raw_sentiment, 4),
                mentions=p.mentions,
                bullish=p.bullish,
                bearish=p.bearish,
                neutral=p.neutral,
            )
            for p in series
        ],
    )
    # History of closed buckets is stable, so it can be cached for longer.
    await cache.set_json(key, response.model_dump(mode="json"), ttl=60)
    return response


@app.get("/movers", response_model=MoversResponse, tags=["sentiment"])
async def get_movers(
    aggregator: Aggregator,
    cache: Cache,
    window: WindowQuery = "1h",
    direction: Annotated[str, Query(pattern="^(both|bullish|bearish)$")] = "both",
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    min_mentions: Annotated[int | None, Query(ge=1)] = None,
) -> MoversResponse:
    """The tickers with the strongest sentiment right now."""
    _validate_window(window)
    cfg = get_settings()

    key = cache.key(
        "movers", window=window, direction=direction, limit=limit, min_mentions=min_mentions
    )
    cached = await cache.get_json(key)
    if cached is not None:
        return MoversResponse.model_validate(cached)

    points = await aggregator.top_movers(
        window=window, limit=limit, min_mentions=min_mentions, direction=direction
    )
    band = cfg.sentiment.neutral_band
    response = MoversResponse(
        window=window,
        direction=direction,
        as_of=datetime.now(UTC),
        movers=[
            MoverItem(
                ticker=p.ticker,
                sentiment=round(p.sentiment, 4),
                mentions=p.mentions,
                label="bullish" if p.sentiment > band else "bearish" if p.sentiment < -band else "neutral",
            )
            for p in points
        ],
    )
    await cache.set_json(key, response.model_dump(mode="json"))
    return response


@app.get("/mentions/{ticker}", response_model=MentionsResponse, tags=["sentiment"])
async def get_mentions(
    universe: Universe,
    ticker: Annotated[str, Path(description="Ticker symbol.")],
    window: WindowQuery = "1h",
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    source: Annotated[str | None, Query(description="Filter to one source.")] = None,
) -> MentionsResponse:
    """The individual mentions behind a signal.

    Uncached: this is a debugging and audit endpoint, and a stale answer here is
    worse than a slow one.
    """
    symbol = _validate_ticker(ticker, universe)
    _validate_window(window)
    _, lookback = BUCKETS[window]
    since = datetime.now(UTC) - lookback

    rows = await db.fetch_all(
        """
        SELECT source, kind, created_at, sentiment, sentiment_label, model_name,
               match_method, match_confidence, weight, channel, author, url, text_excerpt
        FROM mentions
        WHERE ticker = :ticker
          AND created_at >= :since
          AND (:source IS NULL OR source = :source)
        ORDER BY weight DESC, created_at DESC
        LIMIT :limit
        """,
        {"ticker": symbol, "since": since, "source": source, "limit": limit},
    )
    total = await db.fetch_one(
        """
        SELECT COUNT(*) AS n FROM mentions
        WHERE ticker = :ticker AND created_at >= :since
          AND (:source IS NULL OR source = :source)
        """,
        {"ticker": symbol, "since": since, "source": source},
    )

    return MentionsResponse(
        ticker=symbol,
        window=window,
        total=int((total or {}).get("n", 0)),
        mentions=[
            MentionItem(
                source=row["source"],
                kind=row["kind"],
                created_at=row["created_at"],
                sentiment=round(float(row["sentiment"]), 4),
                label=row["sentiment_label"],
                model_name=row["model_name"],
                match_method=row["match_method"],
                match_confidence=round(float(row["match_confidence"]), 4),
                weight=round(float(row["weight"]), 4),
                channel=row["channel"],
                author=row["author"],
                url=row["url"],
                excerpt=(row["text_excerpt"] or "")[:280] or None,
            )
            for row in rows
        ],
    )


# --------------------------------------------------------------------- metadata


@app.get("/tickers", response_model=list[TickerInfo], tags=["metadata"])
async def list_tickers(
    universe: Universe,
    query: Annotated[str | None, Query(description="Filter by symbol or name.")] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
) -> list[TickerInfo]:
    """The ticker universe the pipeline matches against."""
    entries = universe.entries()
    if query:
        needle = query.lower()
        entries = [
            e
            for e in entries
            if needle in e.ticker.lower()
            or needle in e.name.lower()
            or any(needle in a.lower() for a in e.aliases)
        ]
    entries.sort(key=lambda e: e.ticker)
    return [
        TickerInfo(
            ticker=e.ticker,
            name=e.name,
            exchange=e.exchange or None,
            sector=e.sector or None,
            aliases=e.aliases,
            is_ambiguous=e.is_ambiguous,
        )
        for e in entries[:limit]
    ]


@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health(cache: Cache) -> HealthResponse:
    """Liveness and dependency check, for load balancers and alerting."""
    database_ok = await db.healthcheck()
    cache_ok = False
    depth: dict[str, int] = {}

    try:
        await cache.set_json("adanos:api:health", {"ok": True}, ttl=10)
        cache_ok = (await cache.get_json("adanos:api:health")) is not None
    except Exception:  # noqa: BLE001
        cache_ok = False

    try:
        consumer = RawStreamConsumer("api-probe")
        depth = await consumer.depth()
        await consumer.close()
    except Exception as exc:  # noqa: BLE001 - the probe is best-effort
        log.debug("api.queue_probe_failed", error=str(exc))

    status = "ok" if database_ok else "degraded"
    return HealthResponse(
        status=status,
        database=database_ok,
        cache=cache_ok,
        queue_depth=depth.get("length"),
        queue_lag=depth.get("lag"),
        version=__version__,
    )


@app.get("/stats", response_model=StatsResponse, tags=["ops"])
async def stats(cache: Cache, universe: Universe) -> StatsResponse:
    """Throughput counters, for dashboards and a quick sanity check."""
    rows = await db.fetch_all(
        """
        SELECT
            (SELECT COUNT(*) FROM mentions WHERE created_at >= now() - INTERVAL '1 hour') AS m_hour,
            (SELECT COUNT(*) FROM mentions WHERE created_at >= now() - INTERVAL '1 day')  AS m_day,
            (SELECT COUNT(*) FROM raw_documents
              WHERE created_at >= now() - INTERVAL '1 hour')                              AS d_hour
        """
    )
    by_source = await db.fetch_all(
        """
        SELECT source, COUNT(*) AS n
        FROM mentions
        WHERE created_at >= now() - INTERVAL '1 hour'
        GROUP BY source
        """
    )
    head = rows[0] if rows else {}
    return StatsResponse(
        tickers=len(universe),
        mentions_last_hour=int(head.get("m_hour", 0) or 0),
        mentions_last_day=int(head.get("m_day", 0) or 0),
        documents_last_hour=int(head.get("d_hour", 0) or 0),
        by_source_last_hour={row["source"]: int(row["n"]) for row in by_source},
        cache=cache.stats(),
    )


@app.get("/", include_in_schema=False)
async def root() -> JSONResponse:
    return JSONResponse(
        {
            "service": "adanos-sentiment-api",
            "version": __version__,
            "docs": "/docs",
            "endpoints": [
                "/sentiment/{ticker}",
                "/sentiment?tickers=AAPL,NVDA",
                "/sentiment/{ticker}/history",
                "/movers",
                "/mentions/{ticker}",
                "/tickers",
                "/health",
                "/stats",
            ],
        }
    )


# -------------------------------------------------------------------- validation


def _validate_window(window: str) -> None:
    if window not in BUCKETS:
        raise HTTPException(
            status_code=422, detail=f"unknown window {window!r}; expected one of {WINDOWS}"
        )


def _validate_ticker(ticker: str, universe: TickerUniverse) -> str:
    symbol = ticker.strip().upper().lstrip("$")
    if not symbol:
        raise HTTPException(status_code=422, detail="ticker is required")
    # An unknown symbol is a 404 rather than an empty signal: the pipeline never
    # produces mentions for it, so a zero would be misleading.
    if symbol not in universe:
        raise HTTPException(status_code=404, detail=f"unknown ticker {symbol!r}")
    return symbol


def _parse_ticker_list(raw: str, universe: TickerUniverse, maximum: int) -> list[str]:
    symbols = [t.strip().upper().lstrip("$") for t in raw.split(",") if t.strip()]
    if not symbols:
        raise HTTPException(status_code=422, detail="at least one ticker is required")
    if len(symbols) > maximum:
        raise HTTPException(
            status_code=422, detail=f"at most {maximum} tickers per request, got {len(symbols)}"
        )
    unknown = [s for s in symbols if s not in universe]
    if unknown:
        raise HTTPException(status_code=404, detail=f"unknown tickers: {', '.join(unknown[:10])}")
    # Preserve request order, drop duplicates.
    return list(dict.fromkeys(symbols))

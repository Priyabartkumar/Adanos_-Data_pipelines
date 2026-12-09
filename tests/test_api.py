"""The API layer: validation, caching, and the response contract.

The aggregator and database are stubbed, so these tests cover the HTTP surface
rather than the SQL: route wiring, parameter validation, the cached path, and the
shape consumers depend on.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from adanos.api.cache import ResponseCache  # noqa: E402
from adanos.api.models import SentimentResponse  # noqa: E402
from adanos.schemas import SignalPoint  # noqa: E402


class StubAggregator:
    """Returns fixed signals; records what it was asked for."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def _point(self, ticker: str, window: str, sentiment: float = 0.64) -> SignalPoint:
        return SignalPoint(
            ticker=ticker,
            bucket_start=datetime(2026, 1, 1, tzinfo=UTC),
            bucket=window,
            sentiment=sentiment,
            raw_sentiment=sentiment - 0.1,
            mentions=12,
            weight_sum=18.5,
            bullish=9,
            bearish=2,
            neutral=1,
            by_source={"reddit": 0.7, "news": 0.4},
            mentions_by_source={"reddit": 8, "news": 4},
            concentration=0.55,
        )

    async def live_signal(self, ticker: str, window: str = "1h", **kw):
        self.calls.append(("live_signal", ticker, window))
        return None if ticker == "GME" else self._point(ticker, window)

    async def live_signals(self, tickers: list[str], window: str = "1h", **kw):
        self.calls.append(("live_signals", tuple(tickers), window))
        return {t: self._point(t, window) for t in tickers if t != "GME"}

    async def history(self, ticker: str, bucket: str = "1h", points: int = 48):
        self.calls.append(("history", ticker, bucket, points))
        return [self._point(ticker, bucket, 0.1 * i) for i in range(3)]

    async def top_movers(self, window="1h", limit=20, min_mentions=None, direction="both"):
        self.calls.append(("top_movers", window, limit, direction))
        return [self._point("NVDA", window, 0.8), self._point("TSLA", window, -0.6)]


class NullCache(ResponseCache):
    """A cache that always misses, so every test hits the stub aggregator."""

    def __init__(self) -> None:
        super().__init__(redis=None, ttl=1)

    async def get_json(self, key: str):
        self.misses += 1
        return None

    async def set_json(self, key: str, value, ttl=None) -> None:
        return None


@pytest.fixture
def client(universe):
    from adanos.api import main as api_main

    app = api_main.app
    aggregator = StubAggregator()
    cache = NullCache()

    # Entering TestClient runs the real lifespan, which builds a live
    # SignalAggregator and ResponseCache onto app.state. The stubs are therefore
    # installed *after* startup, from locals the lifespan cannot clobber.
    with TestClient(app, raise_server_exceptions=True) as test_client:
        app.state.universe = universe
        app.state.aggregator = aggregator
        app.state.cache = cache
        app.state.settings = None
        yield test_client


# ----------------------------------------------------------- the main endpoint


def test_sentiment_returns_the_signal(client) -> None:
    response = client.get("/sentiment/NVDA")
    assert response.status_code == 200
    body = response.json()
    assert body["ticker"] == "NVDA"
    assert body["sentiment"] == pytest.approx(0.64)
    assert body["label"] == "bullish"
    assert body["mentions"] == 12
    assert body["confident"] is True


def test_response_exposes_its_own_reliability(client) -> None:
    """Consumers need to know when a number is thin or one-sided."""
    body = client.get("/sentiment/NVDA").json()
    for field in ("raw_sentiment", "concentration", "confident", "by_source"):
        assert field in body


def test_lowercase_and_dollar_prefixed_tickers_are_accepted(client) -> None:
    assert client.get("/sentiment/nvda").json()["ticker"] == "NVDA"
    assert client.get("/sentiment/$nvda").json()["ticker"] == "NVDA"


def test_a_ticker_with_no_mentions_is_not_an_error(client) -> None:
    """Absence of signal is a valid answer, not a 404."""
    body = client.get("/sentiment/GME").json()
    assert body["sentiment"] == 0.0
    assert body["mentions"] == 0
    assert body["confident"] is False


def test_unknown_ticker_is_a_404(client) -> None:
    """A zero for a symbol we never match would be misleading."""
    assert client.get("/sentiment/ZZZZ").status_code == 404


def test_unknown_window_is_rejected(client) -> None:
    response = client.get("/sentiment/NVDA", params={"window": "3y"})
    assert response.status_code == 422
    assert "window" in response.json()["detail"]


@pytest.mark.parametrize("window", ["5m", "15m", "1h", "4h", "1d", "7d"])
def test_every_documented_window_works(client, window: str) -> None:
    assert client.get("/sentiment/NVDA", params={"window": window}).status_code == 200


# -------------------------------------------------------------------- batch


def test_batch_returns_one_signal_per_ticker(client) -> None:
    body = client.get("/sentiment", params={"tickers": "NVDA,AAPL,TSLA"}).json()
    assert set(body["signals"]) == {"NVDA", "AAPL", "TSLA"}


def test_batch_uses_a_single_query(client) -> None:
    """A watchlist refresh must not be N queries."""
    client.get("/sentiment", params={"tickers": "NVDA,AAPL,TSLA"})
    calls = client.app.state.aggregator.calls
    assert sum(1 for c in calls if c[0] == "live_signals") == 1


def test_batch_reports_tickers_with_no_mentions(client) -> None:
    body = client.get("/sentiment", params={"tickers": "NVDA,GME"}).json()
    assert body["missing"] == ["GME"]
    assert "GME" not in body["signals"]


def test_batch_rejects_an_unknown_ticker(client) -> None:
    assert client.get("/sentiment", params={"tickers": "NVDA,ZZZZ"}).status_code == 404


def test_batch_enforces_the_request_cap(client) -> None:
    many = ",".join(["NVDA"] * 200)
    assert client.get("/sentiment", params={"tickers": many}).status_code == 422


def test_batch_requires_at_least_one_ticker(client) -> None:
    assert client.get("/sentiment", params={"tickers": " , "}).status_code == 422


def test_batch_deduplicates_while_keeping_order(client) -> None:
    client.get("/sentiment", params={"tickers": "NVDA,AAPL,NVDA"})
    call = next(c for c in client.app.state.aggregator.calls if c[0] == "live_signals")
    assert call[1] == ("NVDA", "AAPL")


# ------------------------------------------------------------------- other


def test_history_returns_a_series(client) -> None:
    body = client.get("/sentiment/NVDA/history", params={"bucket": "1h", "points": 3}).json()
    assert body["ticker"] == "NVDA"
    assert len(body["points"]) == 3
    assert "bucket_start" in body["points"][0]


def test_history_point_count_is_bounded(client) -> None:
    assert client.get("/sentiment/NVDA/history", params={"points": 10_000}).status_code == 422


def test_movers_are_labelled(client) -> None:
    body = client.get("/movers").json()
    labels = {m["ticker"]: m["label"] for m in body["movers"]}
    assert labels["NVDA"] == "bullish"
    assert labels["TSLA"] == "bearish"


@pytest.mark.parametrize("direction", ["both", "bullish", "bearish"])
def test_movers_directions(client, direction: str) -> None:
    assert client.get("/movers", params={"direction": direction}).status_code == 200


def test_movers_rejects_an_unknown_direction(client) -> None:
    assert client.get("/movers", params={"direction": "sideways"}).status_code == 422


def test_tickers_lists_the_universe(client) -> None:
    body = client.get("/tickers").json()
    assert any(t["ticker"] == "NVDA" for t in body)


def test_tickers_can_be_searched_by_name(client) -> None:
    body = client.get("/tickers", params={"query": "nvid"}).json()
    assert [t["ticker"] for t in body] == ["NVDA"]


def test_root_advertises_the_endpoints(client) -> None:
    body = client.get("/").json()
    assert "/sentiment/{ticker}" in body["endpoints"]


def test_openapi_schema_is_generated(client) -> None:
    schema = client.get("/openapi.json").json()
    assert "/sentiment/{ticker}" in schema["paths"]


# ------------------------------------------------------- the response model


def test_label_follows_the_neutral_band() -> None:
    def label(value: float) -> str:
        point = SignalPoint(
            ticker="X", bucket_start=datetime.now(UTC), bucket="1h",
            sentiment=value, mentions=10,
        )
        return SentimentResponse.from_signal(
            point, neutral_band=0.05, min_mentions=3
        ).label

    assert label(0.5) == "bullish"
    assert label(-0.5) == "bearish"
    assert label(0.01) == "neutral"


def test_thin_signals_are_flagged_not_hidden() -> None:
    """The number is still returned; it is just marked as not confident."""
    point = SignalPoint(
        ticker="X", bucket_start=datetime.now(UTC), bucket="1h",
        sentiment=0.9, mentions=1,
    )
    response = SentimentResponse.from_signal(point, neutral_band=0.05, min_mentions=3)
    assert response.sentiment == pytest.approx(0.9)
    assert response.confident is False


# ----------------------------------------------------------------- the cache


def test_cache_keys_separate_different_parameters() -> None:
    cache = ResponseCache(redis=None, ttl=10)
    assert cache.key("sentiment", ticker="NVDA", window="1h") != cache.key(
        "sentiment", ticker="NVDA", window="1d"
    )


def test_cache_keys_are_order_independent() -> None:
    cache = ResponseCache(redis=None, ttl=10)
    assert cache.key("s", a=1, b=2) == cache.key("s", b=2, a=1)


async def test_cache_without_redis_degrades_to_a_miss() -> None:
    """A Redis outage must not fail requests."""
    cache = ResponseCache(redis=None, ttl=10)
    assert await cache.get_json("any") is None
    await cache.set_json("any", {"a": 1})  # must not raise


async def test_cached_loader_runs_on_a_miss() -> None:
    cache = ResponseCache(redis=None, ttl=10)
    calls = {"n": 0}

    async def loader() -> dict:
        calls["n"] += 1
        return {"value": 1}

    assert await cache.cached("ns", loader, key="x") == {"value": 1}
    assert calls["n"] == 1

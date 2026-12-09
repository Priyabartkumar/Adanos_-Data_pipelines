"""Retry classification: what is worth retrying and what is not."""

from __future__ import annotations

import httpx
import pytest

from adanos.collectors.retry import (
    PermanentSourceError,
    RateLimited,
    TransientSourceError,
    classify_response,
    parse_retry_after,
    with_retries,
)
from adanos.config import RetryConfig


def _response(status: int, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        status, headers=headers or {}, request=httpx.Request("GET", "https://example.test/x")
    )


def test_success_passes_through() -> None:
    classify_response(_response(200))  # must not raise


def test_429_becomes_rate_limited_with_hint() -> None:
    with pytest.raises(RateLimited) as caught:
        classify_response(_response(429, {"retry-after": "7"}))
    assert caught.value.retry_after == 7.0


@pytest.mark.parametrize("status", [500, 502, 503, 504, 408])
def test_server_errors_are_transient(status: int) -> None:
    with pytest.raises(TransientSourceError):
        classify_response(_response(status))


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_client_errors_are_permanent(status: int) -> None:
    """A 401 will fail identically next time; retrying only wastes quota."""
    with pytest.raises(PermanentSourceError):
        classify_response(_response(status))


def test_parse_retry_after_handles_x_rate_limit_reset() -> None:
    import time

    reset = time.time() + 30
    wait = parse_retry_after(_response(429, {"x-rate-limit-reset": str(reset)}))
    assert wait is not None and 25 <= wait <= 31


async def test_with_retries_recovers_after_transient_failures() -> None:
    attempts = {"n": 0}

    async def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise TransientSourceError("boom")
        return "ok"

    cfg = RetryConfig(attempts=5, initial_backoff=0.01, max_backoff=0.05)
    assert await with_retries(flaky, cfg) == "ok"
    assert attempts["n"] == 3


async def test_with_retries_does_not_retry_permanent_errors() -> None:
    attempts = {"n": 0}

    async def broken() -> None:
        attempts["n"] += 1
        raise PermanentSourceError("bad credentials")

    cfg = RetryConfig(attempts=5, initial_backoff=0.01)
    with pytest.raises(PermanentSourceError):
        await with_retries(broken, cfg)
    assert attempts["n"] == 1


async def test_rate_limit_hook_receives_the_server_hint() -> None:
    """The bucket must be drained for the window the server named."""
    seen: list[float] = []

    async def on_rate_limit(seconds: float) -> None:
        seen.append(seconds)

    calls = {"n": 0}

    async def limited() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RateLimited(retry_after=0.05)
        return "ok"

    cfg = RetryConfig(attempts=3, initial_backoff=0.01, max_backoff=0.05)
    assert await with_retries(limited, cfg, on_rate_limit=on_rate_limit) == "ok"
    assert seen == [0.05]

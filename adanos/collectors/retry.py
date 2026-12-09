"""Retry policy for source calls, built on tenacity.

What is retried: transport errors, 429, and 5xx. What is not: 4xx other than 429,
because a 401 or a malformed query will fail identically on the next attempt.

A 429 carrying `Retry-After` is honoured exactly; everything else backs off
exponentially with jitter so a fleet of collectors does not retry in lockstep.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TypeVar

import httpx
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from adanos.config import RetryConfig
from adanos.logging_setup import get_logger

log = get_logger(__name__)

T = TypeVar("T")

RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


class RateLimited(Exception):
    """A 429. Carries the server's own wait hint when it gave one."""

    def __init__(self, retry_after: float | None = None, message: str = "rate limited") -> None:
        super().__init__(message)
        self.retry_after = retry_after


class TransientSourceError(Exception):
    """A 5xx or other server-side failure worth retrying."""


class PermanentSourceError(Exception):
    """Bad credentials, a bad query, a 404. Retrying cannot help."""


def classify_response(response: httpx.Response) -> None:
    """Raise the right exception type for a non-2xx response."""
    status = response.status_code
    if status < 400:
        return
    if status == 429:
        raise RateLimited(retry_after=parse_retry_after(response), message=f"429 from {response.url}")
    if status in RETRYABLE_STATUS:
        raise TransientSourceError(f"{status} from {response.url}")
    raise PermanentSourceError(f"{status} from {response.url}: {response.text[:200]}")


def parse_retry_after(response: httpx.Response) -> float | None:
    """Read Retry-After, or X-Rate-Limit-Reset as an epoch (X uses the latter)."""
    raw = response.headers.get("retry-after")
    if raw:
        try:
            return float(raw)
        except ValueError:
            # Retry-After may instead be an HTTP-date.
            try:
                when = parsedate_to_datetime(raw)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=UTC)
                return max(0.0, (when - datetime.now(UTC)).total_seconds())
            except (TypeError, ValueError):
                return None
    reset = response.headers.get("x-rate-limit-reset")
    if reset:
        try:
            return max(0.0, float(reset) - time.time())
        except ValueError:
            return None
    return None


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, PermanentSourceError):
        return False
    return isinstance(
        exc,
        RateLimited
        | TransientSourceError
        | httpx.TransportError
        | httpx.HTTPStatusError
        | asyncio.TimeoutError
        | ConnectionError,
    )


def _log_attempt(state: RetryCallState) -> None:
    exc = state.outcome.exception() if state.outcome else None
    log.warning(
        "collector.retry",
        attempt=state.attempt_number,
        sleeping=round(state.next_action.sleep, 2) if state.next_action else 0,
        error=f"{type(exc).__name__}: {exc}" if exc else None,
    )


def retrying(cfg: RetryConfig) -> AsyncRetrying:
    """Build an AsyncRetrying configured from settings."""
    return AsyncRetrying(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(cfg.attempts),
        wait=wait_exponential_jitter(
            initial=cfg.initial_backoff,
            max=cfg.max_backoff,
            jitter=cfg.initial_backoff * cfg.jitter,
        ),
        before_sleep=_log_attempt,
        reraise=True,
    )


async def with_retries(
    fn: Callable[[], Awaitable[T]],
    cfg: RetryConfig,
    *,
    on_rate_limit: Callable[[float], Awaitable[None]] | None = None,
) -> T:
    """Call `fn`, retrying per `cfg`.

    `on_rate_limit` lets the caller drain its token bucket for the server's
    suggested wait, so the next request is not issued into a closed window.
    """
    async for attempt in retrying(cfg):
        with attempt:
            try:
                return await fn()
            except RateLimited as exc:
                wait = exc.retry_after
                if wait is None:
                    wait = min(cfg.max_backoff, cfg.initial_backoff * (2 ** attempt.retry_state.attempt_number))
                    wait *= 1 + random.random() * cfg.jitter
                if on_rate_limit is not None:
                    await on_rate_limit(wait)
                raise
    raise RuntimeError("unreachable: tenacity always returns or raises")

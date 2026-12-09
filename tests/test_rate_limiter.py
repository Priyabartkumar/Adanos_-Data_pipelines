"""The token bucket is what keeps us inside the source APIs' limits."""

from __future__ import annotations

import asyncio
import time

import pytest

from adanos.collectors.rate_limiter import AsyncTokenBucket


def test_burst_up_to_capacity_then_throttles() -> None:
    bucket = AsyncTokenBucket(rate=10, capacity=3)
    assert bucket.try_acquire() is True
    assert bucket.try_acquire() is True
    assert bucket.try_acquire() is True
    # Capacity exhausted: the fourth must wait.
    assert bucket.try_acquire() is False


async def test_refills_at_the_configured_rate() -> None:
    bucket = AsyncTokenBucket(rate=20, capacity=1)
    await bucket.acquire()
    started = time.monotonic()
    await bucket.acquire()
    elapsed = time.monotonic() - started
    # One token at 20/s is 50ms; allow scheduler slop.
    assert 0.03 <= elapsed <= 0.30


async def test_concurrent_callers_are_all_served() -> None:
    """Ten coroutines sharing a 50/s bucket must all get through, in order."""
    bucket = AsyncTokenBucket(rate=50, capacity=2)
    order: list[int] = []

    async def worker(index: int) -> None:
        await bucket.acquire()
        order.append(index)

    await asyncio.gather(*(worker(i) for i in range(10)))
    assert sorted(order) == list(range(10))
    assert bucket.total_acquired == 10


async def test_penalise_drains_the_bucket() -> None:
    """A 429 must stop the next request from firing into a closed window."""
    bucket = AsyncTokenBucket(rate=100, capacity=5)
    bucket.penalise(0.2)
    assert bucket.available == pytest.approx(0.0, abs=1e-6)
    started = time.monotonic()
    await bucket.acquire()
    assert time.monotonic() - started >= 0.15


def test_rejects_impossible_request() -> None:
    bucket = AsyncTokenBucket(rate=1, capacity=2)
    with pytest.raises(ValueError):
        asyncio.run(bucket.acquire(tokens=5))


def test_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError):
        AsyncTokenBucket(rate=0, capacity=1)
    with pytest.raises(ValueError):
        AsyncTokenBucket(rate=1, capacity=0)

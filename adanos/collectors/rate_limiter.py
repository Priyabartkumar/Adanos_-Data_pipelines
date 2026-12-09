"""Token-bucket rate limiting.

A bucket holds `capacity` tokens and refills at `rate` per second. A caller takes
a token before each request and waits when the bucket is dry. This shapes a burst
into a steady rate, which is what the source APIs actually police.

`AsyncTokenBucket` is per-process. `DistributedTokenBucket` keeps the bucket in
Redis so several collector replicas share one source's quota.
"""

from __future__ import annotations

import asyncio
import time
from types import TracebackType

import redis.asyncio as aioredis

from adanos.logging_setup import get_logger

log = get_logger(__name__)


class AsyncTokenBucket:
    """In-process token bucket. Safe for concurrent callers in one event loop."""

    def __init__(self, rate: float, capacity: float, name: str = "bucket") -> None:
        if rate <= 0 or capacity <= 0:
            raise ValueError("rate and capacity must be positive")
        self.rate = rate
        self.capacity = capacity
        self.name = name
        self._tokens = capacity
        self._updated = time.monotonic()
        self._lock = asyncio.Lock()
        self.total_waited = 0.0
        self.total_acquired = 0

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._updated
        if elapsed > 0:
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
            self._updated = now

    async def acquire(self, tokens: float = 1.0) -> float:
        """Wait until `tokens` are available, then take them. Returns seconds waited."""
        if tokens > self.capacity:
            raise ValueError(f"cannot acquire {tokens} from a bucket of {self.capacity}")
        waited = 0.0
        while True:
            async with self._lock:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    self.total_acquired += 1
                    self.total_waited += waited
                    return waited
                deficit = tokens - self._tokens
                sleep_for = deficit / self.rate
            # Sleep outside the lock so other callers can refill-check meanwhile.
            await asyncio.sleep(sleep_for)
            waited += sleep_for

    def try_acquire(self, tokens: float = 1.0) -> bool:
        """Non-blocking take. Returns False when the bucket is dry."""
        self._refill()
        if self._tokens >= tokens:
            self._tokens -= tokens
            self.total_acquired += 1
            return True
        return False

    @property
    def available(self) -> float:
        self._refill()
        return self._tokens

    def penalise(self, seconds: float) -> None:
        """Drain the bucket for `seconds`, after a 429 or a Retry-After header."""
        self._refill()
        self._tokens = 0.0
        self._updated = time.monotonic() + max(0.0, seconds)
        log.warning("ratelimit.penalised", bucket=self.name, seconds=round(seconds, 2))

    async def __aenter__(self) -> AsyncTokenBucket:
        await self.acquire()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


class DistributedTokenBucket:
    """A bucket shared across processes, held in Redis.

    The refill maths runs inside a Lua script so the read-modify-write is atomic;
    two replicas cannot both see the last token.
    """

    # KEYS[1]=bucket key  ARGV: rate, capacity, now_ms, requested
    _LUA = """
    local data = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
    local rate = tonumber(ARGV[1])
    local capacity = tonumber(ARGV[2])
    local now = tonumber(ARGV[3])
    local want = tonumber(ARGV[4])

    local tokens = tonumber(data[1])
    local ts = tonumber(data[2])
    if tokens == nil then
        tokens = capacity
        ts = now
    end

    local elapsed = math.max(0, now - ts) / 1000.0
    tokens = math.min(capacity, tokens + elapsed * rate)

    local wait = 0
    if tokens >= want then
        tokens = tokens - want
    else
        wait = math.ceil(((want - tokens) / rate) * 1000)
    end

    redis.call('HMSET', KEYS[1], 'tokens', tokens, 'ts', now)
    redis.call('PEXPIRE', KEYS[1], math.ceil((capacity / rate) * 1000) + 60000)
    return wait
    """

    def __init__(
        self,
        redis: aioredis.Redis,
        name: str,
        rate: float,
        capacity: float,
        key_prefix: str = "adanos:rl",
    ) -> None:
        self._redis = redis
        self.name = name
        self.rate = rate
        self.capacity = capacity
        self._key = f"{key_prefix}:{name}"
        self._script = redis.register_script(self._LUA)

    async def acquire(self, tokens: float = 1.0) -> float:
        """Wait for capacity across all replicas. Returns seconds waited."""
        waited = 0.0
        while True:
            now_ms = int(time.time() * 1000)
            wait_ms = int(
                await self._script(
                    keys=[self._key],
                    args=[self.rate, self.capacity, now_ms, tokens],
                )
            )
            if wait_ms <= 0:
                return waited
            sleep_for = wait_ms / 1000.0
            await asyncio.sleep(sleep_for)
            waited += sleep_for

    async def penalise(self, seconds: float) -> None:
        """Push the bucket's clock forward so every replica backs off together."""
        future_ms = int((time.time() + max(0.0, seconds)) * 1000)
        await self._redis.hset(self._key, mapping={"tokens": 0, "ts": future_ms})
        await self._redis.pexpire(self._key, int(seconds * 1000) + 60_000)
        log.warning("ratelimit.penalised_shared", bucket=self.name, seconds=round(seconds, 2))

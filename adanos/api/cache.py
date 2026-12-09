"""Redis response caching for the API.

The signal for a ticker changes at most once per rollup interval, but a busy
watchlist can ask for it many times a second. A short TTL therefore removes
nearly all of the database load at the cost of a few seconds of staleness, which
for a sentiment signal is not a meaningful cost.

Cache keys are built from the full parameter set, so a 1h window and a 1d window
cannot collide. A miss, a Redis outage, or a serialisation failure all fall
through to the database rather than erroring: the cache is an optimisation, never
a dependency.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import redis.asyncio as aioredis
from pydantic import BaseModel

from adanos.config import get_settings
from adanos.logging_setup import get_logger

log = get_logger(__name__)

T = TypeVar("T")

_KEY_PREFIX = "adanos:api"


class ResponseCache:
    """Short-TTL JSON cache in front of the aggregation queries."""

    def __init__(self, redis: aioredis.Redis | None = None, ttl: int | None = None) -> None:
        settings = get_settings()
        self._redis = redis
        self._ttl = ttl if ttl is not None else settings.redis.cache_ttl
        self._url = settings.redis.url
        self.hits = 0
        self.misses = 0
        self.errors = 0

    async def connect(self) -> None:
        if self._redis is None:
            self._redis = aioredis.from_url(self._url, decode_responses=True)
            log.info("cache.connected", ttl=self._ttl)

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None

    # ------------------------------------------------------------------- public

    @staticmethod
    def key(namespace: str, **params: Any) -> str:
        """A stable key for a namespace and its parameters."""
        canonical = json.dumps(params, sort_keys=True, default=str, separators=(",", ":"))
        digest = hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:16]
        return f"{_KEY_PREFIX}:{namespace}:{digest}"

    async def get_json(self, key: str) -> Any | None:
        if self._redis is None:
            return None
        try:
            raw = await self._redis.get(key)
        except Exception as exc:  # noqa: BLE001 - never fail a request on the cache
            self.errors += 1
            log.warning("cache.get_failed", error=str(exc))
            return None
        if raw is None:
            self.misses += 1
            return None
        self.hits += 1
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    async def set_json(self, key: str, value: Any, ttl: int | None = None) -> None:
        if self._redis is None:
            return
        try:
            await self._redis.set(
                key,
                json.dumps(value, default=str, separators=(",", ":")),
                ex=ttl if ttl is not None else self._ttl,
            )
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            log.warning("cache.set_failed", error=str(exc))

    async def cached(
        self,
        namespace: str,
        loader: Callable[[], Awaitable[T]],
        *,
        ttl: int | None = None,
        **params: Any,
    ) -> T:
        """Return the cached value for these parameters, or load and store it."""
        key = self.key(namespace, **params)
        hit = await self.get_json(key)
        if hit is not None:
            return hit  # type: ignore[return-value]

        value = await loader()
        await self.set_json(key, _serialisable(value), ttl=ttl)
        return value

    async def invalidate(self, namespace: str | None = None) -> int:
        """Drop cached entries, for a namespace or all of them.

        SCAN rather than KEYS, so invalidating does not block Redis while the
        pipeline is writing to it.
        """
        if self._redis is None:
            return 0
        pattern = f"{_KEY_PREFIX}:{namespace}:*" if namespace else f"{_KEY_PREFIX}:*"
        removed = 0
        try:
            async for key in self._redis.scan_iter(match=pattern, count=500):
                await self._redis.delete(key)
                removed += 1
        except Exception as exc:  # noqa: BLE001
            log.warning("cache.invalidate_failed", error=str(exc))
        return removed

    def stats(self) -> dict[str, object]:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "errors": self.errors,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
            "ttl": self._ttl,
        }


def _serialisable(value: Any) -> Any:
    """Convert pydantic models and containers of them into plain JSON types."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_serialisable(item) for item in value]
    if isinstance(value, dict):
        return {k: _serialisable(v) for k, v in value.items()}
    return value

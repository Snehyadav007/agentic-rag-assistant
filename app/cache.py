"""Answer cache: Redis when available, otherwise a small in-memory TTL cache.

Cache keys include the question only; the cache is cleared whenever new documents are ingested,
so answers never go stale relative to the index.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time

log = logging.getLogger(__name__)
PREFIX = "rag:answer:"


def cache_key(question: str) -> str:
    normalized = " ".join(question.lower().split())
    return PREFIX + hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class MemoryCache:
    def __init__(self, ttl_seconds: int = 3600):
        self.ttl = ttl_seconds
        self._data: dict[str, tuple[float, str]] = {}

    def get(self, question: str) -> dict | None:
        item = self._data.get(cache_key(question))
        if not item or item[0] < time.time():
            return None
        return json.loads(item[1])

    def set(self, question: str, value: dict) -> None:
        self._data[cache_key(question)] = (time.time() + self.ttl, json.dumps(value))

    def clear(self) -> None:
        self._data.clear()


class RedisCache:
    def __init__(self, client, ttl_seconds: int = 3600):
        self.client = client
        self.ttl = ttl_seconds

    def get(self, question: str) -> dict | None:
        raw = self.client.get(cache_key(question))
        return json.loads(raw) if raw else None

    def set(self, question: str, value: dict) -> None:
        self.client.setex(cache_key(question), self.ttl, json.dumps(value))

    def clear(self) -> None:
        for key in self.client.scan_iter(PREFIX + "*"):
            self.client.delete(key)


def make_cache(redis_url: str | None, ttl_seconds: int):
    if redis_url:
        try:
            import redis

            client = redis.Redis.from_url(redis_url, decode_responses=True)
            client.ping()
            log.info("Using Redis cache at %s", redis_url)
            return RedisCache(client, ttl_seconds)
        except Exception as exc:
            log.warning("Redis unavailable (%s); using in-memory cache", exc)
    return MemoryCache(ttl_seconds)

import hashlib
import json
import time
from abc import ABC, abstractmethod

from app.core.config import settings


class QueryCache(ABC):
    @abstractmethod
    def get(self, key: str) -> dict | None: ...

    @abstractmethod
    def set(self, key: str, value: dict) -> None: ...


class InMemoryQueryCache(QueryCache):
    """TTL-respecting in-memory cache — used when Redis isn't reachable.

    Keeps the service usable in local dev / CI without a Redis dependency,
    while `RedisQueryCache` provides the shared, persistent cache described
    in production (reduces repeated embedding + LLM calls for popular
    questions).
    """

    def __init__(self, ttl_seconds: int):
        self.ttl_seconds = ttl_seconds
        self._store: dict[str, tuple[float, dict]] = {}

    def get(self, key: str) -> dict | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.time() > expires_at:
            del self._store[key]
            return None
        return value

    def set(self, key: str, value: dict) -> None:
        self._store[key] = (time.time() + self.ttl_seconds, value)


class RedisQueryCache(QueryCache):
    def __init__(self, redis_url: str, ttl_seconds: int):
        import redis

        self.client = redis.from_url(redis_url, decode_responses=True)
        self.ttl_seconds = ttl_seconds

    def get(self, key: str) -> dict | None:
        raw = self.client.get(key)
        return json.loads(raw) if raw else None

    def set(self, key: str, value: dict) -> None:
        self.client.set(key, json.dumps(value), ex=self.ttl_seconds)


def make_cache_key(question: str, doc_scope: str = "all") -> str:
    digest = hashlib.sha256(
        f"{doc_scope}:{question.strip().lower()}".encode()
    ).hexdigest()
    return f"rag:query:{digest}"


def get_query_cache() -> QueryCache:
    if not settings.CACHE_ENABLED:
        return InMemoryQueryCache(ttl_seconds=0)
    try:
        cache = RedisQueryCache(settings.REDIS_URL, settings.CACHE_TTL_SECONDS)
        cache.client.ping()
        return cache
    except Exception:
        # Redis not reachable (e.g. local dev without Docker Compose up,
        # or CI) — fall back gracefully rather than failing the request.
        return InMemoryQueryCache(settings.CACHE_TTL_SECONDS)

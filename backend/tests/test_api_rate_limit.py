"""Unit tests for the Redis-backed API rate limiter."""

import hashlib

import pytest
from app.api.rate_limit import RateLimiterUnavailable, RedisRateLimiter
from redis.exceptions import ConnectionError


class FakeRedis:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, str, str]] = []
        self.count = 0
        self.failure: ConnectionError | None = None

    def eval(self, script: str, numkeys: int, key: str, window: str) -> int:
        self.calls.append((script, numkeys, key, window))
        if self.failure is not None:
            raise self.failure
        self.count += 1
        return self.count


def test_rate_limiter_uses_an_atomic_script_and_hashed_client_key() -> None:
    limiter = RedisRateLimiter("redis://localhost:6379/0")
    redis = FakeRedis()
    limiter._redis = redis
    client_id = "198.51.100.24"

    assert limiter.consume("chat", client_id, limit=2, window=60)
    assert limiter.consume("chat", client_id, limit=2, window=60)
    assert not limiter.consume("chat", client_id, limit=2, window=60)

    script, key_count, key, window = redis.calls[0]
    assert key_count == 1
    expected_hash = hashlib.sha256(client_id.encode()).hexdigest()
    assert key == f"autoclinic:rate:chat:{expected_hash}"
    assert client_id not in key
    assert "INCR" in script
    assert "EXPIRE" in script
    assert window == "60"


def test_rate_limiter_fails_closed_when_redis_is_unavailable() -> None:
    limiter = RedisRateLimiter("redis://localhost:6379/0")
    redis = FakeRedis()
    redis.failure = ConnectionError("synthetic connection failure")
    limiter._redis = redis

    with pytest.raises(RateLimiterUnavailable):
        limiter.consume("auth", "synthetic-client", limit=10, window=60)

    with pytest.raises(ValueError, match="positive"):
        limiter.consume("auth", "synthetic-client", limit=0, window=60)

"""Redis-backed, fixed-window limits for public API routes."""

from hashlib import sha256
from typing import Protocol, cast

from redis import Redis
from redis.exceptions import RedisError

_INCREMENT_SCRIPT = """
local count = redis.call('INCR', KEYS[1])
if count == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
return count
"""


class RequestRateLimiter(Protocol):
    """Fixed-window request limiter used by chat and authentication routes."""

    def consume(self, scope: str, client_id: str, limit: int, window: int) -> bool:
        """Return whether this request is within the configured window limit."""


class RateLimiterUnavailable(RuntimeError):
    """Raised when the backing Redis service cannot enforce a limit."""


class RedisRateLimiter:
    """Enforce limits atomically in Redis across API workers."""

    def __init__(self, redis_url: str) -> None:
        self._redis = Redis.from_url(redis_url, decode_responses=True)

    def consume(self, scope: str, client_id: str, limit: int, window: int) -> bool:
        """Increment a hashed client key and return whether it remains allowed."""
        if limit < 1 or window < 1:
            raise ValueError("Rate limits and windows must be positive")
        key_hash = sha256(client_id.encode("utf-8")).hexdigest()
        try:
            result = self._redis.eval(
                _INCREMENT_SCRIPT,
                1,
                f"autoclinic:rate:{scope}:{key_hash}",
                str(window),
            )
            count = int(cast(int | str | bytes, result))
        except RedisError as exc:
            raise RateLimiterUnavailable(
                "Rate limiting is unavailable"
            ) from exc
        return count <= limit

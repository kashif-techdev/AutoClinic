"""Thread-safe sliding-window request limiting by provider and model."""

from collections import defaultdict, deque
from collections.abc import Callable
from threading import Lock
from time import monotonic, sleep


class RateLimiter:
    """Limit requests per minute independently for each provider/model pair."""

    def __init__(
        self,
        requests_per_minute: int,
        *,
        clock: Callable[[], float] = monotonic,
        sleep_fn: Callable[[float], None] = sleep,
    ) -> None:
        if requests_per_minute < 1:
            raise ValueError("requests_per_minute must be at least 1")
        self._limit = requests_per_minute
        self._clock = clock
        self._sleep = sleep_fn
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def acquire(self, provider: str, model: str) -> None:
        """Wait until a request slot is available for this provider and model."""
        key = f"{provider}/{model}"
        with self._lock:
            while True:
                now = self._clock()
                history = self._requests[key]
                while history and now - history[0] >= 60:
                    history.popleft()
                if len(history) < self._limit:
                    history.append(now)
                    return
                self._sleep(max(0.0, history[0] + 60 - now))

"""Retry, rate-limit, fallback, cache, and usage policies for model clients."""

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from time import perf_counter, sleep
from uuid import UUID

from app.llm.base import LLMClient, LLMError, LLMResponse, ProviderError
from app.llm.cache import LLMCache
from app.llm.limiter import RateLimiter
from app.llm.usage import UsageRecorder


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential backoff policy with a jitter ceiling."""

    max_attempts: int = 3
    base_delay_seconds: float = 0.25
    max_delay_seconds: float = 8.0
    jitter_seconds: float = 0.25

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if (
            min(
                self.base_delay_seconds,
                self.max_delay_seconds,
                self.jitter_seconds,
            )
            < 0
        ):
            raise ValueError("Retry delays cannot be negative")


class LLMService:
    """Apply shared request policies around a primary and optional fallback."""

    def __init__(
        self,
        client: LLMClient,
        *,
        fallback_client: LLMClient | None = None,
        environment: str = "dev",
        limiter: RateLimiter | None = None,
        cache: LLMCache | None = None,
        usage: UsageRecorder | None = None,
        role: str = "main",
        retry_policy: RetryPolicy | None = None,
        sleep_fn: Callable[[float], None] = sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self._client = client
        self._fallback = fallback_client
        self._environment = environment
        self._limiter = limiter
        self._cache = cache
        self._usage = usage
        self._role = role
        self._retry = retry_policy or RetryPolicy()
        self._sleep = sleep_fn
        self._jitter = jitter_fn

    def chat(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None = None,
        response_schema: Mapping[str, object] | None = None,
        *,
        session_id: UUID | None = None,
        **opts: object,
    ) -> LLMResponse:
        """Return a cached or live response, recording usage metadata only."""
        primary_key = self._cache_key(
            self._client, messages, tools, response_schema, opts
        )
        if self._cache is not None:
            cached = self._cache.get(primary_key)
            if cached is not None:
                cached_response = replace(cached, cached=True, latency_ms=0)
                self._record_success(cached_response, session_id)
                return cached_response

        primary_started = perf_counter()
        try:
            response = self._request(
                self._client, messages, tools, response_schema, opts
            )
            cache_key = primary_key
        except LLMError as primary_error:
            self._record_failure(
                self._client,
                session_id,
                primary_error,
                latency_ms=int((perf_counter() - primary_started) * 1000),
            )
            if (
                self._fallback is None
                or self._environment == "eval"
                or isinstance(primary_error, ProviderError)
                and primary_error.code == "llm_cache_read_error"
            ):
                raise
            fallback_key = self._cache_key(
                self._fallback, messages, tools, response_schema, opts
            )
            fallback_cached = (
                self._cache.get(fallback_key) if self._cache is not None else None
            )
            if fallback_cached is not None:
                response = replace(fallback_cached, cached=True, latency_ms=0)
                self._record_success(response, session_id)
                return response
            fallback_started = perf_counter()
            try:
                response = self._request(
                    self._fallback, messages, tools, response_schema, opts
                )
            except LLMError as fallback_error:
                self._record_failure(
                    self._fallback,
                    session_id,
                    fallback_error,
                    latency_ms=int((perf_counter() - fallback_started) * 1000),
                )
                raise
            cache_key = fallback_key

        self._record_success(response, session_id)
        if self._cache is not None:
            self._cache.put(cache_key, response)
        return response

    def _request(
        self,
        client: LLMClient,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        response_schema: Mapping[str, object] | None,
        opts: Mapping[str, object],
    ) -> LLMResponse:
        for attempt in range(self._retry.max_attempts):
            if self._limiter is not None:
                self._limiter.acquire(client.provider, client.model)
            try:
                return client.chat(
                    messages,
                    tools=tools,
                    response_schema=response_schema,
                    **opts,
                )
            except ProviderError as exc:
                if not exc.retryable or attempt + 1 == self._retry.max_attempts:
                    raise
                delay = min(
                    self._retry.max_delay_seconds,
                    self._retry.base_delay_seconds * (2**attempt),
                )
                self._sleep(delay + self._jitter(0.0, self._retry.jitter_seconds))
        raise AssertionError("Retry loop exited without returning or raising")

    def _cache_key(
        self,
        client: LLMClient,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        response_schema: Mapping[str, object] | None,
        opts: Mapping[str, object],
    ) -> str:
        if self._cache is None:
            return ""
        params: dict[str, object] = dict(opts)
        if response_schema is not None:
            params["response_schema"] = response_schema
        return self._cache.key(client.provider, client.model, messages, tools, params)

    def _record_success(self, response: LLMResponse, session_id: UUID | None) -> None:
        if self._usage is not None:
            self._usage.record_success(response, role=self._role, session_id=session_id)

    def _record_failure(
        self,
        client: LLMClient,
        session_id: UUID | None,
        error: LLMError,
        *,
        latency_ms: int,
    ) -> None:
        if self._usage is not None:
            self._usage.record_failure(
                provider=client.provider,
                model=client.model,
                role=self._role,
                session_id=session_id,
                latency_ms=latency_ms,
                error_code=error.code,
            )

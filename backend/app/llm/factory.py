"""Construct a configured provider client for a fast or main application role."""

from typing import Literal

from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.llm.base import LLMClient, ProviderConfigurationError
from app.llm.cache import LLMCache
from app.llm.fake import FakeLLM
from app.llm.gemini_client import GeminiClient
from app.llm.limiter import RateLimiter
from app.llm.service import LLMService, RetryPolicy
from app.llm.usage import UsageRecorder
from app.llm.xai_client import XAIClient


def create_client(
    provider: str, model: str, *, api_key: str | None = None
) -> LLMClient:
    """Build a supported provider adapter without making a network request."""
    if provider == "gemini":
        return GeminiClient(model, api_key)
    if provider == "xai":
        return XAIClient(model, api_key)
    if provider == "fake":
        return FakeLLM(model=model)
    raise ProviderConfigurationError(
        f"Unsupported LLM provider: {provider}",
        code="unsupported_provider",
    )


def create_role_client(role: Literal["fast", "main"], settings: Settings) -> LLMClient:
    """Build the client configured for a named application role."""
    provider = getattr(settings, f"llm_provider_{role}")
    model = getattr(settings, f"llm_model_{role}")
    api_key = {
        "gemini": settings.gemini_api_key,
        "xai": settings.xai_api_key,
    }.get(provider)
    return create_client(provider, model, api_key=api_key)


def create_role_services(
    settings: Settings,
    sessions: sessionmaker[Session],
) -> tuple[LLMService, LLMService]:
    """Create fast and main services with shared cache, limiter, and usage tracking."""
    limiter = RateLimiter(settings.llm_rate_limit_rpm)
    cache = LLMCache(
        settings.llm_cache_dir,
        environment=settings.environment,
        enabled=settings.llm_cache_enabled,
    )
    usage = UsageRecorder(sessions)
    retry_policy = RetryPolicy(max_attempts=settings.llm_max_attempts)
    fallback = None
    if settings.llm_fallback_provider and settings.llm_fallback_model:
        fallback = create_client(
            settings.llm_fallback_provider,
            settings.llm_fallback_model,
            api_key={
                "gemini": settings.gemini_api_key,
                "xai": settings.xai_api_key,
            }.get(settings.llm_fallback_provider),
        )

    fast = LLMService(
        create_role_client("fast", settings),
        fallback_client=fallback,
        environment=settings.environment,
        limiter=limiter,
        cache=cache,
        usage=usage,
        role="fast",
        retry_policy=retry_policy,
    )
    main = LLMService(
        create_role_client("main", settings),
        fallback_client=fallback,
        environment=settings.environment,
        limiter=limiter,
        cache=cache,
        usage=usage,
        role="main",
        retry_policy=retry_policy,
    )
    return fast, main

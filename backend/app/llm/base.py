"""Shared types and errors for language model providers."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol


class LLMError(RuntimeError):
    """Base error for a model request or provider configuration failure."""

    def __init__(self, message: str, *, code: str = "llm_error") -> None:
        super().__init__(message)
        self.code = code


class ProviderError(LLMError):
    """A provider rejected or failed to process a request."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "provider_error",
        retryable: bool = False,
    ) -> None:
        super().__init__(message, code=code)
        self.retryable = retryable


class DailyQuotaExceeded(ProviderError):
    """A provider's daily quota is exhausted and must not be retried."""

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"{provider} daily quota is exhausted",
            code="daily_quota_exceeded",
            retryable=False,
        )


class ProviderConfigurationError(LLMError):
    """A provider cannot be configured for the requested operation."""


@dataclass(frozen=True)
class ToolCall:
    """A model-requested function call; execution remains application-owned."""

    id: str
    name: str
    arguments: Mapping[str, object]


@dataclass(frozen=True)
class LLMResponse:
    """Normalized text, tool calls, usage, and timing for one model response."""

    provider: str
    model: str
    text: str
    tool_calls: tuple[ToolCall, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    cached: bool = False


class LLMClient(Protocol):
    """The common synchronous chat interface implemented by provider clients."""

    provider: str
    model: str

    def chat(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None = None,
        response_schema: Mapping[str, object] | None = None,
        **opts: object,
    ) -> LLMResponse:
        """Return a normalized model response for text chat messages."""

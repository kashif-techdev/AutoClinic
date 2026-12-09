"""Unit tests for provider adapters and shared language model policies."""

import json
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import cast

import httpx
import pytest
from app.config import Settings
from app.llm.base import (
    LLMError,
    LLMResponse,
    ProviderConfigurationError,
    ProviderError,
)
from app.llm.cache import LLMCache
from app.llm.factory import create_role_client, create_role_services
from app.llm.fake import FakeLLM
from app.llm.gemini_client import GeminiClient
from app.llm.limiter import RateLimiter
from app.llm.service import LLMService, RetryPolicy
from app.llm.usage import TokenPrice, load_pricing
from app.llm.xai_client import XAIClient
from sqlalchemy.orm import sessionmaker

_MESSAGES = [{"role": "user", "content": "synthetic request"}]


def test_fake_llm_is_scriptable_and_does_not_make_requests() -> None:
    fake = FakeLLM(["first", "second"])

    assert fake.chat(_MESSAGES).text == "first"
    assert fake.chat(_MESSAGES).text == "second"
    assert len(fake.calls) == 2
    with pytest.raises(LLMError, match="script is exhausted"):
        fake.chat(_MESSAGES)


def test_gemini_adapter_maps_messages_tools_schema_and_usage() -> None:
    received: dict[str, object] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        received["url"] = str(request.url)
        received["api_key_header"] = request.headers.get("x-goog-api-key")
        received["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Found a doctor."},
                                {
                                    "functionCall": {
                                        "name": "search_doctors",
                                        "args": {"specialty": "dentistry"},
                                    }
                                },
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 17,
                    "candidatesTokenCount": 4,
                },
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handle))
    client = GeminiClient("verified-model", "test-key", http_client=http_client)
    response = client.chat(
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Find a dentist."},
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "search_doctors",
                    "description": "Search the directory.",
                    "parameters": {"type": "object"},
                },
            }
        ],
        response_schema={"type": "object"},
        temperature=0.1,
        max_output_tokens=80,
    )

    assert response.text == "Found a doctor."
    assert response.tool_calls[0].name == "search_doctors"
    assert response.tool_calls[0].arguments == {"specialty": "dentistry"}
    assert (response.input_tokens, response.output_tokens) == (17, 4)
    assert str(received["url"]).startswith(
        "https://generativelanguage.googleapis.com/v1beta/models/verified-model"
    )
    assert received["api_key_header"] == "test-key"
    assert "test-key" not in str(received["url"])
    body = cast(dict[str, object], received["body"])
    assert body["systemInstruction"] == {"parts": [{"text": "Be concise."}]}
    generation = cast(dict[str, object], body["generationConfig"])
    assert generation["responseJsonSchema"] == {"type": "object"}
    assert generation["maxOutputTokens"] == 80
    http_client.close()


def test_gemini_daily_quota_error_names_provider() -> None:
    http_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                429,
                json={"error": {"message": "daily quota exceeded for this model"}},
            )
        )
    )
    client = GeminiClient("verified-model", "test-key", http_client=http_client)

    with pytest.raises(ProviderError, match="Gemini daily quota"):
        client.chat(_MESSAGES)

    http_client.close()


def test_xai_adapter_uses_responses_api_without_server_storage() -> None:
    received: dict[str, object] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        received["url"] = str(request.url)
        received["authorization"] = request.headers["Authorization"]
        received["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Here are slots."}],
                    },
                    {
                        "type": "function_call",
                        "call_id": "call-1",
                        "name": "get_slots",
                        "arguments": '{"doctor_id":"fake-id"}',
                    },
                ],
                "usage": {"input_tokens": 22, "output_tokens": 6},
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handle))
    client = XAIClient("grok-4.7", "test-key", http_client=http_client)
    response = client.chat(
        [
            {"role": "system", "content": "Use only clinic data."},
            {"role": "user", "content": "Show availability."},
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_slots",
                    "description": "Find available times.",
                    "parameters": {"type": "object"},
                },
            }
        ],
    )

    assert response.text == "Here are slots."
    assert response.tool_calls[0].id == "call-1"
    assert response.tool_calls[0].arguments == {"doctor_id": "fake-id"}
    assert (response.input_tokens, response.output_tokens) == (22, 6)
    assert received["url"] == "https://api.x.ai/v1/responses"
    assert received["authorization"] == "Bearer test-key"
    body = cast(dict[str, object], received["body"])
    assert body["store"] is False
    assert body["instructions"] == "Use only clinic data."
    tools = cast(list[dict[str, object]], body["tools"])
    assert tools[0]["name"] == "get_slots"
    http_client.close()


def test_xai_adapter_rejects_unverified_schema_mode() -> None:
    http_client = httpx.Client()
    client = XAIClient("grok-4.7", "test-key", http_client=http_client)

    with pytest.raises(ProviderConfigurationError, match="schemas are not supported"):
        client.chat(_MESSAGES, response_schema={"type": "object"})
    http_client.close()


def test_provider_clients_require_credentials_without_sending_requests() -> None:
    http_client = httpx.Client()
    gemini = GeminiClient("some-model", None, http_client=http_client)
    with pytest.raises(ProviderConfigurationError, match="GEMINI_API_KEY"):
        gemini.chat(_MESSAGES)
    http_client.close()


def test_rate_limiter_tracks_provider_and_model_windows() -> None:
    now = [0.0]
    waits: list[float] = []

    def advance(seconds: float) -> None:
        waits.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(1, clock=lambda: now[0], sleep_fn=advance)
    limiter.acquire("gemini", "fast")
    limiter.acquire("gemini", "fast")
    limiter.acquire("gemini", "main")

    assert waits == [60.0]


def test_service_retries_per_minute_limit_but_not_daily_quota() -> None:
    calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429, json={"error": {"message": "per-minute request limit"}}
            )
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Okay."}],
                    }
                ],
                "usage": {"input_tokens": 2, "output_tokens": 1},
            },
        )

    client = XAIClient(
        "grok-4.7",
        "test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    )
    delays: list[float] = []
    service = LLMService(
        client,
        retry_policy=RetryPolicy(max_attempts=3),
        sleep_fn=delays.append,
        jitter_fn=lambda _low, _high: 0.0,
    )

    assert service.chat(_MESSAGES).text == "Okay."
    assert calls == 2
    assert delays == [0.25]

    calls = 0

    def daily_quota(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            429,
            json={"error": {"message": "daily quota exceeded for this model"}},
        )

    daily_client = XAIClient(
        "grok-4.7",
        "test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(daily_quota)),
    )
    service = LLMService(
        daily_client,
        retry_policy=RetryPolicy(max_attempts=3),
        sleep_fn=lambda _delay: pytest.fail("daily quota must not be retried"),
    )
    with pytest.raises(ProviderError, match="xAI daily quota"):
        service.chat(_MESSAGES)
    assert calls == 1


def test_service_cache_uses_hashes_and_reuses_responses(tmp_path: Path) -> None:
    secret_prompt = "synthetic phone 555-0101"
    fake = FakeLLM(["a safe response"])
    cache = LLMCache(tmp_path / "cache", environment="dev", enabled=True)
    service = LLMService(fake, cache=cache)

    first = service.chat([{"role": "user", "content": secret_prompt}])
    second = service.chat([{"role": "user", "content": secret_prompt}])

    assert first.text == second.text == "a safe response"
    assert not first.cached
    assert second.cached
    assert len(fake.calls) == 1
    cache_files = list((tmp_path / "cache").glob("*.json"))
    assert len(cache_files) == 1
    assert secret_prompt not in cache_files[0].name
    assert secret_prompt not in cache_files[0].read_text(encoding="utf-8")
    assert cache_files[0].stat().st_mode & 0o777 == 0o600


def test_cache_rejects_non_dev_and_eval_environments(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="only allowed in dev or eval"):
        LLMCache(tmp_path, environment="prod", enabled=True)


class _FailingClient:
    provider = "primary"
    model = "primary-model"

    def chat(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None = None,
        response_schema: Mapping[str, object] | None = None,
        **opts: object,
    ) -> LLMResponse:
        raise ProviderError("unavailable", code="unavailable")


def test_fallback_is_available_outside_eval_but_disabled_for_eval() -> None:
    fallback = FakeLLM(["fallback response"])
    service = LLMService(_FailingClient(), fallback_client=fallback, environment="dev")

    assert service.chat(_MESSAGES).text == "fallback response"
    assert len(fallback.calls) == 1

    eval_fallback = FakeLLM(["must not run"])
    eval_service = LLMService(
        _FailingClient(),
        fallback_client=eval_fallback,
        environment="eval",
    )
    with pytest.raises(ProviderError, match="unavailable"):
        eval_service.chat(_MESSAGES)
    assert eval_fallback.calls == []


def test_provider_roles_and_unset_pricing_are_configurable() -> None:
    configured = Settings(
        llm_provider_fast="gemini",
        llm_model_fast="configured-fast",
        gemini_api_key="test-key",
    )

    fast_client = create_role_client("fast", configured)

    assert isinstance(fast_client, GeminiClient)
    assert fast_client.model == "configured-fast"
    assert load_pricing() == {}
    price = TokenPrice(
        input_usd_per_million=Decimal("2"),
        output_usd_per_million=Decimal("4"),
    )
    assert price.estimate(100, 50) == Decimal("0.0004")


def test_factory_builds_two_role_services_with_database_usage_tracking() -> None:
    fast, main = create_role_services(Settings(), sessionmaker())

    assert isinstance(fast, LLMService)
    assert isinstance(main, LLMService)

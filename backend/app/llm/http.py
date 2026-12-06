"""Small HTTP helpers shared by remote model adapters."""

from collections.abc import Mapping

import httpx

from app.llm.base import DailyQuotaExceeded, ProviderError


def request_json(
    client: httpx.Client,
    url: str,
    *,
    headers: Mapping[str, str],
    body: Mapping[str, object],
    params: Mapping[str, str] | None = None,
) -> Mapping[str, object]:
    """Send a JSON request and convert provider failures to safe typed errors."""
    try:
        response = client.post(
            url,
            headers=dict(headers),
            json=dict(body),
            params=dict(params) if params is not None else None,
        )
    except httpx.TimeoutException as exc:
        raise ProviderError(
            "The model provider request timed out",
            code="provider_timeout",
            retryable=True,
        ) from exc
    except httpx.TransportError as exc:
        raise ProviderError(
            "The model provider could not be reached",
            code="provider_transport_error",
            retryable=True,
        ) from exc

    if response.is_error:
        if response.status_code == 429 and _is_daily_quota(response.text):
            provider = "Gemini" if "generativelanguage.googleapis.com" in url else "xAI"
            raise DailyQuotaExceeded(provider)
        retryable = response.status_code == 429 or response.status_code >= 500
        code = f"http_{response.status_code}"
        raise ProviderError(
            f"The model provider returned HTTP {response.status_code}",
            code=code,
            retryable=retryable,
        )

    try:
        payload: object = response.json()
    except ValueError as exc:
        raise ProviderError(
            "The model provider returned invalid JSON",
            code="invalid_provider_json",
            retryable=False,
        ) from exc
    if not isinstance(payload, Mapping):
        raise ProviderError(
            "The model provider returned an invalid response",
            code="invalid_provider_response",
        )
    return payload


def _is_daily_quota(response_text: str) -> bool:
    normalized = response_text.casefold().replace("_", " ").replace("-", " ")
    has_quota = "quota" in normalized or "resource exhausted" in normalized
    return has_quota and ("daily" in normalized or "per day" in normalized)

"""Private on-disk response cache for synthetic development and evaluation."""

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from app.llm.base import LLMResponse, ProviderError, ToolCall


class LLMCache:
    """Cache normalized responses under a content-derived, non-reversible key."""

    def __init__(self, directory: Path, *, environment: str, enabled: bool) -> None:
        if enabled and environment not in {"dev", "eval"}:
            raise ValueError("LLM response caching is only allowed in dev or eval")
        self._directory = directory
        self.enabled = enabled

    def key(
        self,
        provider: str,
        model: str,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        params: Mapping[str, object],
    ) -> str:
        serialized = json.dumps(
            {
                "provider": provider,
                "model": model,
                "messages": messages,
                "tools": tools or [],
                "params": params,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def get(self, key: str) -> LLMResponse | None:
        if not self.enabled:
            return None
        path = self._directory / f"{key}.json"
        if not path.exists():
            return None
        try:
            raw: object = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProviderError(
                "The local model cache entry could not be read",
                code="llm_cache_read_error",
            ) from exc
        return _response_from_json(raw)

    def put(self, key: str, response: LLMResponse) -> None:
        if not self.enabled:
            return
        self._directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self._directory, 0o700)
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=".llm-cache-", dir=self._directory
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(file_descriptor, "w", encoding="utf-8") as file:
                os.fchmod(file.fileno(), 0o600)
                json.dump(_response_to_json(response), file, ensure_ascii=False)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_path, self._directory / f"{key}.json")
        finally:
            temporary_path.unlink(missing_ok=True)


def _response_to_json(response: LLMResponse) -> dict[str, object]:
    return {
        "provider": response.provider,
        "model": response.model,
        "text": response.text,
        "tool_calls": [
            {"id": call.id, "name": call.name, "arguments": dict(call.arguments)}
            for call in response.tool_calls
        ],
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "latency_ms": response.latency_ms,
    }


def _response_from_json(value: object) -> LLMResponse:
    if not isinstance(value, dict):
        raise ProviderError("The local model cache entry is invalid")
    provider = value.get("provider")
    model = value.get("model")
    text = value.get("text")
    tool_calls_raw = value.get("tool_calls")
    if (
        not isinstance(provider, str)
        or not isinstance(model, str)
        or not isinstance(text, str)
        or not isinstance(tool_calls_raw, list)
    ):
        raise ProviderError("The local model cache entry is invalid")
    tool_calls: list[ToolCall] = []
    for item in tool_calls_raw:
        if not isinstance(item, dict):
            raise ProviderError("The local model cache entry has invalid tool calls")
        call_id, name, arguments = (
            item.get("id"),
            item.get("name"),
            item.get("arguments"),
        )
        if (
            not isinstance(call_id, str)
            or not isinstance(name, str)
            or not isinstance(arguments, Mapping)
        ):
            raise ProviderError("The local model cache entry has invalid tool calls")
        tool_calls.append(ToolCall(call_id, name, arguments))
    return replace(
        LLMResponse(
            provider=provider,
            model=model,
            text=text,
            tool_calls=tuple(tool_calls),
            input_tokens=_nonnegative_int(value.get("input_tokens")),
            output_tokens=_nonnegative_int(value.get("output_tokens")),
            latency_ms=_nonnegative_int(value.get("latency_ms")),
        ),
        cached=True,
        latency_ms=0,
    )


def _nonnegative_int(value: object) -> int:
    return value if isinstance(value, int) and value >= 0 else 0

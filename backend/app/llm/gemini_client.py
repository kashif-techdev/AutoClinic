"""Google Gemini Developer API adapter."""

from collections.abc import Mapping, Sequence
from time import perf_counter
from typing import cast

import httpx

from app.llm.base import (
    LLMResponse,
    ProviderConfigurationError,
    ProviderError,
    ToolCall,
)
from app.llm.http import request_json

_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models"


class GeminiClient:
    """Call Gemini's generateContent endpoint without retaining prompt content."""

    provider = "gemini"

    def __init__(
        self,
        model: str,
        api_key: str | None,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._client = http_client or httpx.Client(timeout=30.0)

    def chat(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None = None,
        response_schema: Mapping[str, object] | None = None,
        **opts: object,
    ) -> LLMResponse:
        if not self._api_key:
            raise ProviderConfigurationError(
                "GEMINI_API_KEY is required to use the Gemini provider",
                code="missing_gemini_api_key",
            )
        contents, system_instruction = _convert_messages(messages)
        body: dict[str, object] = {"contents": contents}
        if system_instruction:
            body["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        if tools:
            body["tools"] = [{"functionDeclarations": _convert_tools(tools)}]

        generation_config = _generation_config(opts)
        if response_schema is not None:
            generation_config["responseMimeType"] = "application/json"
            generation_config["responseJsonSchema"] = dict(response_schema)
        if generation_config:
            body["generationConfig"] = generation_config

        start = perf_counter()
        payload = request_json(
            self._client,
            f"{_ENDPOINT}/{self.model}:generateContent",
            provider_name="Gemini",
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self._api_key,
            },
            body=body,
        )
        latency_ms = int((perf_counter() - start) * 1000)
        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ProviderError(
                "Gemini returned no response candidate",
                code="empty_provider_response",
            )
        candidate = _mapping(candidates[0], "Gemini candidate")
        content = _mapping(candidate.get("content"), "Gemini content")
        parts = content.get("parts")
        if not isinstance(parts, list):
            raise ProviderError("Gemini response has no content parts")

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for index, value in enumerate(parts):
            part = _mapping(value, "Gemini content part")
            text = part.get("text")
            if isinstance(text, str):
                text_parts.append(text)
            function_call = part.get("functionCall")
            if function_call is not None:
                function = _mapping(function_call, "Gemini function call")
                name = function.get("name")
                arguments = function.get("args")
                if not isinstance(name, str) or not isinstance(arguments, Mapping):
                    raise ProviderError("Gemini returned an invalid function call")
                tool_calls.append(
                    ToolCall(
                        id=f"gemini-{index}",
                        name=name,
                        arguments=cast(Mapping[str, object], arguments),
                    )
                )

        usage = payload.get("usageMetadata")
        usage_mapping = usage if isinstance(usage, Mapping) else {}
        return LLMResponse(
            provider=self.provider,
            model=self.model,
            text="".join(text_parts),
            tool_calls=tuple(tool_calls),
            input_tokens=_token_count(usage_mapping.get("promptTokenCount")),
            output_tokens=_token_count(usage_mapping.get("candidatesTokenCount")),
            latency_ms=latency_ms,
        )


def _convert_messages(
    messages: Sequence[Mapping[str, object]],
) -> tuple[list[dict[str, object]], str]:
    contents: list[dict[str, object]] = []
    system_messages: list[str] = []
    tool_names: dict[str, str] = {}
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role == "system":
            if isinstance(content, str):
                system_messages.append(content)
            continue
        if role == "tool":
            name = message.get("name")
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str):
                name = tool_names.get(call_id, name)
            if not isinstance(name, str):
                raise ProviderConfigurationError(
                    "Gemini tool results require a function name"
                )
            result = content if isinstance(content, str) else ""
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": name,
                                "response": {"content": result},
                            }
                        }
                    ],
                }
            )
            continue
        if role not in {"user", "assistant"}:
            raise ProviderConfigurationError("Unsupported Gemini message role")

        parts: list[dict[str, object]] = []
        if isinstance(content, str) and content:
            parts.append({"text": content})
        raw_calls = message.get("tool_calls")
        if role == "assistant" and isinstance(raw_calls, list):
            for value in raw_calls:
                call = _mapping(value, "assistant tool call")
                call_id = call.get("id")
                function = _mapping(call.get("function"), "assistant function")
                name = function.get("name")
                raw_arguments = function.get("arguments", "{}")
                if isinstance(raw_arguments, str):
                    import json

                    try:
                        arguments: object = json.loads(raw_arguments)
                    except json.JSONDecodeError as exc:
                        raise ProviderConfigurationError(
                            "Tool call arguments must be valid JSON"
                        ) from exc
                else:
                    arguments = raw_arguments
                if (
                    not isinstance(name, str)
                    or not isinstance(arguments, Mapping)
                    or not isinstance(call_id, str)
                ):
                    raise ProviderConfigurationError("Invalid assistant tool call")
                tool_names[call_id] = name
                parts.append(
                    {
                        "functionCall": {
                            "name": name,
                            "args": dict(cast(Mapping[str, object], arguments)),
                        }
                    }
                )
        if parts:
            contents.append(
                {"role": "model" if role == "assistant" else "user", "parts": parts}
            )
    if not contents:
        raise ProviderConfigurationError("At least one Gemini chat message is required")
    return contents, "\n".join(system_messages)


def _convert_tools(
    tools: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    declarations: list[dict[str, object]] = []
    for tool in tools:
        function = tool.get("function", tool)
        function_mapping = _mapping(function, "function tool")
        name = function_mapping.get("name")
        if not isinstance(name, str):
            raise ProviderConfigurationError("Function tools require a name")
        declaration: dict[str, object] = {"name": name}
        for key in ("description", "parameters"):
            if key in function_mapping:
                declaration["parameters" if key == "parameters" else key] = (
                    function_mapping[key]
                )
        declarations.append(declaration)
    return declarations


def _generation_config(opts: Mapping[str, object]) -> dict[str, object]:
    supported = {
        "temperature": "temperature",
        "top_p": "topP",
        "top_k": "topK",
        "max_output_tokens": "maxOutputTokens",
    }
    unknown = set(opts) - set(supported)
    if unknown:
        raise ProviderConfigurationError(
            f"Unsupported Gemini generation options: {', '.join(sorted(unknown))}"
        )
    return {supported[key]: value for key, value in opts.items()}


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ProviderError(f"{label} is invalid", code="invalid_provider_response")
    return cast(Mapping[str, object], value)


def _token_count(value: object) -> int:
    return value if isinstance(value, int) and value >= 0 else 0

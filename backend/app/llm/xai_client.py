"""xAI Grok Responses API adapter."""

import json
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

_ENDPOINT = "https://api.x.ai/v1/responses"


class XAIClient:
    """Call xAI's Responses endpoint without retaining server-side history."""

    provider = "xai"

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
                "XAI_API_KEY is required to use the xAI provider",
                code="missing_xai_api_key",
            )
        if response_schema is not None:
            raise ProviderConfigurationError(
                "Structured response schemas are not supported by the xAI adapter"
            )
        supported_options = {
            "temperature",
            "top_p",
            "max_output_tokens",
            "tool_choice",
            "parallel_tool_calls",
            "reasoning_effort",
        }
        unknown = set(opts) - supported_options
        if unknown:
            raise ProviderConfigurationError(
                f"Unsupported xAI chat options: {', '.join(sorted(unknown))}"
            )
        instructions, input_items = _convert_messages(messages)
        body: dict[str, object] = {
            "model": self.model,
            "input": input_items,
            "store": False,
        }
        if instructions:
            body["instructions"] = instructions
        if tools:
            body["tools"] = _convert_tools(tools)
        body.update(opts)

        start = perf_counter()
        payload = request_json(
            self._client,
            _ENDPOINT,
            provider_name="xAI",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            body=body,
        )
        latency_ms = int((perf_counter() - start) * 1000)
        output = payload.get("output")
        if not isinstance(output, list):
            raise ProviderError(
                "xAI returned no response output", code="empty_provider_response"
            )
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for item in output:
            item_mapping = _mapping(item, "xAI response output item")
            item_type = item_mapping.get("type")
            if item_type == "message":
                content = item_mapping.get("content")
                if not isinstance(content, list):
                    raise ProviderError("xAI returned invalid message content")
                for content_item in content:
                    content_mapping = _mapping(content_item, "xAI output content")
                    text = content_mapping.get("text")
                    if content_mapping.get("type") in {
                        "output_text",
                        "refusal",
                    } and isinstance(text, str):
                        text_parts.append(text)
            elif item_type == "function_call":
                tool_calls.append(_tool_call(item_mapping))
        usage = payload.get("usage")
        usage_mapping = usage if isinstance(usage, Mapping) else {}
        return LLMResponse(
            provider=self.provider,
            model=self.model,
            text="".join(text_parts),
            tool_calls=tuple(tool_calls),
            input_tokens=_token_count(usage_mapping.get("input_tokens")),
            output_tokens=_token_count(usage_mapping.get("output_tokens")),
            latency_ms=latency_ms,
        )


def _convert_messages(
    messages: Sequence[Mapping[str, object]],
) -> tuple[str, list[dict[str, object]]]:
    instructions: list[str] = []
    input_items: list[dict[str, object]] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role == "system":
            if isinstance(content, str):
                instructions.append(content)
            continue
        if role == "tool":
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str):
                raise ProviderConfigurationError(
                    "xAI function results require a tool_call_id"
                )
            input_items.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": content if isinstance(content, str) else "",
                }
            )
            continue
        if role not in {"user", "assistant"}:
            raise ProviderConfigurationError("Unsupported xAI message role")
        if isinstance(content, str):
            input_items.append({"role": role, "content": content})
        elif content is not None:
            raise ProviderConfigurationError("xAI chat content must be text")
        raw_calls = message.get("tool_calls")
        if role == "assistant" and isinstance(raw_calls, list):
            for value in raw_calls:
                call = _mapping(value, "assistant tool call")
                function = _mapping(call.get("function"), "assistant function")
                name = function.get("name")
                raw_arguments = function.get("arguments", "{}")
                call_id = call.get("id")
                if isinstance(raw_arguments, Mapping):
                    arguments = json.dumps(raw_arguments, separators=(",", ":"))
                elif isinstance(raw_arguments, str):
                    arguments = raw_arguments
                else:
                    raise ProviderConfigurationError("Invalid assistant tool arguments")
                if not isinstance(call_id, str) or not isinstance(name, str):
                    raise ProviderConfigurationError("Invalid assistant tool call")
                input_items.append(
                    {
                        "type": "function_call",
                        "call_id": call_id,
                        "name": name,
                        "arguments": arguments,
                    }
                )
    if not input_items:
        raise ProviderConfigurationError("At least one xAI chat message is required")
    return "\n".join(instructions), input_items


def _convert_tools(tools: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    converted: list[dict[str, object]] = []
    for tool in tools:
        function = tool.get("function")
        if isinstance(function, Mapping):
            converted.append({"type": "function", **dict(function)})
        else:
            tool_type = tool.get("type", "function")
            if tool_type != "function":
                raise ProviderConfigurationError(
                    "Only function tools are supported by the xAI adapter"
                )
            converted.append({"type": "function", **dict(tool)})
    return converted


def _tool_call(item: Mapping[str, object]) -> ToolCall:
    call_id = item.get("call_id")
    name = item.get("name")
    raw_arguments = item.get("arguments")
    if not isinstance(call_id, str) or not isinstance(name, str):
        raise ProviderError("xAI returned an invalid function call")
    if not isinstance(raw_arguments, str):
        raise ProviderError("xAI returned invalid function arguments")
    try:
        arguments: object = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        raise ProviderError("xAI returned malformed function arguments") from exc
    if not isinstance(arguments, Mapping):
        raise ProviderError("xAI function arguments must be a JSON object")
    return ToolCall(
        id=call_id,
        name=name,
        arguments=cast(Mapping[str, object], arguments),
    )


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ProviderError(f"{label} is invalid", code="invalid_provider_response")
    return cast(Mapping[str, object], value)


def _token_count(value: object) -> int:
    return value if isinstance(value, int) and value >= 0 else 0

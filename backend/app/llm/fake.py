"""Deterministic, scriptable model client for tests and local flows."""

from collections.abc import Mapping, Sequence

from app.llm.base import LLMError, LLMResponse, ToolCall


class FakeLLM:
    """Return queued outputs without network access."""

    provider = "fake"

    def __init__(
        self,
        responses: Sequence[LLMResponse | str] = (),
        *,
        model: str = "fake-scripted",
    ) -> None:
        self.model = model
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def chat(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None = None,
        response_schema: Mapping[str, object] | None = None,
        **opts: object,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "tools": list(tools) if tools is not None else [],
                "response_schema": response_schema,
                "options": opts,
            }
        )
        if not self._responses:
            raise LLMError(
                "FakeLLM response script is exhausted", code="fake_exhausted"
            )
        response = self._responses.pop(0)
        if isinstance(response, str):
            return LLMResponse(self.provider, self.model, response)
        return response

    @staticmethod
    def tool_call(
        name: str, arguments: Mapping[str, object], call_id: str = "fake-call-1"
    ) -> ToolCall:
        """Build a tool call for a scripted fake response."""
        return ToolCall(call_id, name, arguments)

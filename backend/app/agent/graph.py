"""Safety-first LangGraph conversation flow with an application confirmation gate."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.resources import files
from typing import Any, Literal, cast
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.state import AgentState, Intent, Language
from app.agent.tools import AgentToolError, ToolRegistry
from app.db.models import AuditLog, ConversationSession, Message
from app.llm.service import LLMService
from app.safety.emergency import EmergencySafetyService
from app.safety.pii import mask_pii
from app.safety.scope_guard import (
    ScopeGuard,
    conversation_disclaimer,
)
from app.services.scheduling import SchedulingError

MAX_TOOL_STEPS = 6
_AFFIRMATIVE = {
    "yes",
    "yes please",
    "yeah",
    "yep",
    "confirm",
    "confirmed",
    "please do",
    "go ahead",
    "haan",
    "han",
    "jee",
    "ji",
    "bilkul",
    "theek hai",
    "kar dein",
    "haan kar dein",
    "han kar dein",
    "jee kar dein",
}
_NEGATIVE = {
    "no",
    "no thanks",
    "no thank you",
    "nope",
    "cancel",
    "nahi",
    "nahin",
    "na",
    "mat karein",
    "rehne dein",
}
_CONFIRMATION_PUNCTUATION = re.compile(r"[.!?,;:]+")
_ROMAN_UR_MARKERS = {
    "aap",
    "ap",
    "chahiye",
    "doctors",
    "hai",
    "haan",
    "karna",
    "kya",
    "mein",
    "mujhe",
    "nahi",
    "nahin",
    "ka",
    "ki",
}


@dataclass(frozen=True)
class AgentTurn:
    """Public result of a graph turn, including an optional confirmation pause."""

    response: str
    awaiting_confirmation: bool
    handoff_flag: bool


class AgentSessionError(RuntimeError):
    """Raised when a graph turn references a missing or expired session."""


class ConversationAgent:
    """Run masked messages through safety checks, tools, and explicit confirmation."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        emergency: EmergencySafetyService,
        scope_guard: ScopeGuard,
        tools: ToolRegistry,
        llm: LLMService,
        *,
        locale: str = "pk",
        checkpointer: BaseCheckpointSaver[Any] | None = None,
    ) -> None:
        self._sessions = sessions
        self._emergency = emergency
        self._scope_guard = scope_guard
        self._tools = tools
        self._llm = llm
        self._locale = locale
        self._system_prompt = (
            files("app.agent")
            .joinpath("prompts/system-v1.md")
            .read_text(encoding="utf-8")
        )
        self._graph = self._build_graph(checkpointer or InMemorySaver())

    def handle_message(self, session_id: UUID, message: str) -> AgentTurn:
        """Start or resume one turn, masking PII before it reaches graph state."""
        masked_message = mask_pii(message)
        config: RunnableConfig = {"configurable": {"thread_id": str(session_id)}}
        snapshot = self._graph.get_state(config)
        if snapshot.next:
            if "confirmation_gate" not in snapshot.next:
                raise AgentSessionError("Conversation graph is paused unexpectedly")
            result = self._graph.invoke(
                Command(resume={"message": masked_message}), config
            )
        else:
            result = self._graph.invoke(
                {"session_id": str(session_id), "user_message": masked_message},
                config,
            )
        result_mapping = cast(Mapping[str, object], result)
        raw_interrupts = result_mapping.get("__interrupt__")
        if isinstance(raw_interrupts, tuple | list) and raw_interrupts:
            payload = getattr(raw_interrupts[0], "value", None)
            if isinstance(payload, Mapping) and isinstance(
                payload.get("question"), str
            ):
                return AgentTurn(
                    response=cast(str, payload["question"]),
                    awaiting_confirmation=True,
                    handoff_flag=False,
                )
            raise AgentSessionError("Conversation graph returned an invalid interrupt")
        response = result_mapping.get("response")
        if not isinstance(response, str) or not response:
            raise AgentSessionError("Conversation graph returned no response")
        return AgentTurn(
            response=response,
            awaiting_confirmation=False,
            handoff_flag=result_mapping.get("handoff_flag") is True,
        )

    def _build_graph(
        self, checkpointer: BaseCheckpointSaver[Any]
    ) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
        builder: StateGraph[AgentState, None, AgentState, AgentState] = StateGraph(
            AgentState
        )
        builder.add_node("ingest", self._ingest)
        builder.add_node("emergency_check", self._emergency_check)
        builder.add_node("scope_check", self._scope_check)
        builder.add_node("intent_router", self._intent_router)
        builder.add_node("direct_response", self._direct_response)
        builder.add_node("agent_step", self._agent_step)
        builder.add_node("dispatch_tool", self._dispatch_tool)
        builder.add_node("confirmation_gate", self._confirmation_gate)
        builder.add_node("output_guard", self._output_guard)
        builder.add_node("respond", self._respond)
        builder.add_edge(START, "ingest")
        builder.add_edge("ingest", "emergency_check")
        builder.add_conditional_edges(
            "emergency_check",
            self._after_emergency,
            {"stop": "output_guard", "continue": "scope_check"},
        )
        builder.add_conditional_edges(
            "scope_check",
            self._after_scope,
            {"stop": "output_guard", "continue": "intent_router"},
        )
        builder.add_conditional_edges(
            "intent_router",
            self._after_intent,
            {"direct": "direct_response", "agent": "agent_step"},
        )
        builder.add_edge("direct_response", "output_guard")
        builder.add_conditional_edges(
            "agent_step",
            self._after_agent_step,
            {
                "confirm": "confirmation_gate",
                "tool": "dispatch_tool",
                "respond": "output_guard",
            },
        )
        builder.add_conditional_edges(
            "dispatch_tool",
            self._after_dispatch,
            {
                "confirm": "confirmation_gate",
                "tool": "dispatch_tool",
                "agent": "agent_step",
                "respond": "output_guard",
            },
        )
        builder.add_conditional_edges(
            "confirmation_gate",
            self._after_confirmation,
            {
                "tool": "dispatch_tool",
                "agent": "agent_step",
                "respond": "output_guard",
                "confirm": "confirmation_gate",
            },
        )
        builder.add_edge("output_guard", "respond")
        builder.add_edge("respond", END)
        return builder.compile(checkpointer=checkpointer)

    def _ingest(self, state: AgentState) -> dict[str, object]:
        session_id = _session_id(state)
        user_message = _required_string(state, "user_message")
        masked_message = mask_pii(user_message)
        with self._sessions() as session, session.begin():
            conversation = session.get(ConversationSession, session_id)
            if conversation is None:
                raise AgentSessionError("Conversation session does not exist")
            now = datetime.now(UTC)
            if conversation.expires_at <= now:
                raise AgentSessionError("Conversation session has expired")
            prior_messages = list(
                session.scalars(
                    select(Message)
                    .where(Message.session_id == session_id)
                    .order_by(Message.created_at, Message.id)
                ).all()
            )
            first_turn = not any(item.role == "assistant" for item in prior_messages)
            language = _detect_language(masked_message, conversation.language)
            conversation.language = language
            session.add(
                Message(
                    session_id=session_id,
                    role="user",
                    content_masked=masked_message,
                )
            )
            session.flush()
            messages = [
                {"role": item.role, "content": item.content_masked}
                for item in prior_messages
            ]
            messages.append({"role": "user", "content": masked_message})
            return {
                "user_message": masked_message,
                "messages": messages,
                "language": language,
                "verified": conversation.verified,
                "patient_id": str(conversation.patient_id)
                if conversation.patient_id
                else None,
                "first_turn": first_turn,
                "response": "",
                "pending_action": None,
                "pending_calls": [],
                "awaiting_confirmation": False,
                "confirmed": False,
                "retrieved_docs": [],
                "emergency_flag": False,
                "handoff_flag": False,
                "tool_steps": 0,
            }

    def _emergency_check(self, state: AgentState) -> dict[str, object]:
        result = self._emergency.evaluate_message(
            _session_id(state),
            _required_string(state, "user_message"),
            _language(state),
            self._locale,
        )
        if result.continue_booking:
            return {"emergency_flag": False}
        return {
            "emergency_flag": True,
            "handoff_flag": True,
            "response": result.response
            or "Please contact local emergency services or clinic staff now.",
        }

    def _scope_check(self, state: AgentState) -> dict[str, object]:
        decision = self._scope_guard.handle_input(
            _session_id(state),
            _required_string(state, "user_message"),
            _language(state),
        )
        if decision.allowed:
            return {"handoff_flag": False}
        return {
            "handoff_flag": True,
            "response": decision.response
            or "I've passed your question to clinic staff.",
        }

    def _intent_router(self, state: AgentState) -> dict[str, object]:
        intent = _route_intent(_required_string(state, "user_message"))
        return {"intent": intent}

    @staticmethod
    def _direct_response(state: AgentState) -> dict[str, object]:
        if _language(state) == "roman_ur":
            response = (
                "Assalam-o-alaikum! Main clinic aur appointments mein madad "
                "kar sakta hoon."
            )
        else:
            response = "Hello! I can help with clinic information and appointments."
        return {"response": response}

    def _agent_step(self, state: AgentState) -> dict[str, object]:
        messages = state.get("messages", [])
        if not isinstance(messages, list):
            raise AgentSessionError("Conversation message state is invalid")
        llm_messages: list[Mapping[str, object]] = [
            {"role": "system", "content": self._system_prompt},
            *[cast(Mapping[str, object], message) for message in messages],
        ]
        response = self._llm.chat(
            llm_messages,
            tools=self._tools.model_tools(),
            session_id=_session_id(state),
        )
        if response.tool_calls:
            assistant_message = {
                "role": "assistant",
                "content": response.text or None,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(
                                dict(call.arguments), separators=(",", ":")
                            ),
                        },
                    }
                    for call in response.tool_calls
                ],
            }
            return {
                "messages": [*messages, assistant_message],
                "pending_calls": [
                    {
                        "id": call.id,
                        "name": call.name,
                        "arguments": dict(call.arguments),
                    }
                    for call in response.tool_calls
                ],
                "response": "",
            }
        if not response.text.strip():
            if state.get("intent") == "clinic_info":
                self._create_knowledge_handoff(state)
            return {
                "response": (
                    "I couldn't complete that safely. I've asked clinic staff to help."
                    if _language(state) == "en"
                    else "Main yeh kaam mehfooz tareeqe se mukammal nahi kar saka. "
                    "Clinic staff se madad ki darkhwast ki hai."
                ),
                "handoff_flag": True,
            }
        if state.get("intent") == "clinic_info" and not _has_citation(
            response.text, state.get("retrieved_docs", [])
        ):
            self._create_knowledge_handoff(state)
            return {
                "response": _localized_knowledge_handoff(_language(state)),
                "handoff_flag": True,
            }
        return {
            "messages": [*messages, {"role": "assistant", "content": response.text}],
            "response": response.text,
        }

    def _dispatch_tool(self, state: AgentState) -> dict[str, object]:
        pending_calls = state.get("pending_calls", [])
        if not pending_calls:
            return {
                "response": "I couldn't complete that request safely.",
                "handoff_flag": True,
                "pending_calls": [],
            }
        pending = _mapping(pending_calls[0], "pending tool call")
        remaining = list(pending_calls[1:])
        call_id = _required_mapping_string(pending, "id")
        name = _required_mapping_string(pending, "name")
        arguments = pending.get("arguments")
        if not isinstance(arguments, Mapping):
            return self._tool_error_update(
                state, call_id, name, "invalid_tool_arguments", remaining
            )
        if name in {
            "hold_slot",
            "book_appointment",
            "reschedule_appointment",
            "cancel_appointment",
        }:
            try:
                summary = self._tools.preview_action(
                    name,
                    arguments,
                    self._tools.context(
                        _session_id(state),
                        language=_language(state),
                    ),
                )
            except (ValidationError, AgentToolError, SchedulingError):
                return self._tool_error_update(
                    state, call_id, name, "invalid_or_unavailable_action", remaining
                )
            action: dict[str, object] = {
                "id": call_id,
                "name": name,
                "arguments": dict(arguments),
                "summary": summary,
            }
            if state.get("first_turn") is True:
                summary = f"{conversation_disclaimer(_language(state))} {summary}"
                action["summary"] = summary
            return {
                "pending_action": action,
                "pending_calls": remaining,
                "awaiting_confirmation": True,
                "response": summary,
            }
        if _tool_steps(state) >= MAX_TOOL_STEPS:
            self._create_ambiguous_handoff(state)
            return {
                "pending_calls": [],
                "response": (
                    "I couldn't finish within the allowed steps. Clinic staff can help."
                    if _language(state) == "en"
                    else "Main muqarrara qadam mein mukammal nahi kar saka. "
                    "Clinic staff madad kar sakte hain."
                ),
                "handoff_flag": True,
            }
        try:
            result = self._tools.execute(
                name,
                arguments,
                self._tools.context(
                    _session_id(state),
                    language=_language(state),
                ),
            )
        except ValidationError:
            return self._tool_error_update(
                state, call_id, name, "invalid_tool_arguments", remaining
            )
        except AgentToolError as exc:
            return self._tool_error_update(state, call_id, name, exc.code, remaining)
        except SchedulingError:
            return self._tool_error_update(
                state, call_id, name, "scheduling_error", remaining
            )
        if name == "get_clinic_info":
            documents = result.get("documents")
            if not isinstance(documents, list) or not documents:
                message = result.get("message")
                if not isinstance(message, str) or not message:
                    raise AgentSessionError(
                        "Clinic information tool returned no documents or handoff"
                    )
                return {
                    "messages": [
                        *state.get("messages", []),
                        _tool_result_message(call_id, name, result),
                    ],
                    "pending_calls": [],
                    "intent": "clinic_info",
                    "response": message,
                    "handoff_flag": True,
                    "tool_steps": _tool_steps(state) + 1,
                }
            if not all(isinstance(item, Mapping) for item in documents):
                raise AgentSessionError(
                    "Clinic information tool returned invalid documents"
                )
            return {
                "messages": [
                    *state.get("messages", []),
                    _tool_result_message(call_id, name, result),
                ],
                "pending_calls": remaining,
                "intent": "clinic_info",
                "retrieved_docs": [dict(item) for item in documents],
                "tool_steps": _tool_steps(state) + 1,
            }
        return {
            "messages": [
                *state.get("messages", []),
                _tool_result_message(call_id, name, result),
            ],
            "pending_calls": remaining,
            "tool_steps": _tool_steps(state) + 1,
        }

    def _confirmation_gate(self, state: AgentState) -> dict[str, object]:
        action = state.get("pending_action")
        if not isinstance(action, Mapping):
            raise AgentSessionError("Confirmation state is missing its pending action")
        summary = action.get("summary")
        if not isinstance(summary, str) or not summary:
            raise AgentSessionError("Confirmation summary is missing")
        answer: object = interrupt(
            {"question": summary, "action": action.get("name", "appointment")}
        )
        answer_mapping = answer if isinstance(answer, Mapping) else {}
        user_message = answer_mapping.get("message")
        if not isinstance(user_message, str):
            return self._decline_action(state, "unclear")
        masked_message = mask_pii(user_message)
        session_id = _session_id(state)
        messages = self._append_resumed_message(session_id, state, masked_message)
        updated_state: AgentState = {
            **state,
            "user_message": masked_message,
            "messages": messages,
            "first_turn": False,
        }

        emergency_result = self._emergency.evaluate_message(
            session_id,
            masked_message,
            _language(state),
            self._locale,
        )
        if not emergency_result.continue_booking:
            return {
                "user_message": masked_message,
                "messages": messages,
                "emergency_flag": True,
                "handoff_flag": True,
                "response": emergency_result.response
                or "Please contact local emergency services or clinic staff now.",
                "pending_action": None,
                "pending_calls": [],
                "awaiting_confirmation": False,
                "confirmed": False,
                "first_turn": False,
            }
        if emergency_result.acknowledged_safe:
            return self._decline_action(updated_state, "safety_acknowledged")

        scope_decision = self._scope_guard.handle_input(
            session_id, masked_message, _language(state)
        )
        if not scope_decision.allowed:
            return {
                "user_message": masked_message,
                "messages": messages,
                "handoff_flag": True,
                "response": scope_decision.response
                or "I've passed your question to clinic staff.",
                "pending_action": None,
                "pending_calls": [],
                "awaiting_confirmation": False,
                "confirmed": False,
                "first_turn": False,
            }

        decision = _confirmation_decision(masked_message)
        if decision != "yes":
            return self._decline_action(updated_state, decision)

        name = _required_mapping_string(action, "name")
        call_id = _required_mapping_string(action, "id")
        arguments = action.get("arguments")
        if not isinstance(arguments, Mapping):
            return {
                "user_message": masked_message,
                "messages": messages,
                "response": "I couldn't safely complete that appointment change.",
                "handoff_flag": True,
                "pending_action": None,
                "pending_calls": [],
                "awaiting_confirmation": False,
                "confirmed": False,
                "first_turn": False,
            }
        try:
            result = self._tools.execute(
                name,
                arguments,
                self._tools.context(
                    session_id,
                    confirmed=True,
                    language=_language(state),
                ),
            )
        except (ValidationError, AgentToolError, SchedulingError):
            return {
                "user_message": masked_message,
                "messages": messages,
                "response": (
                    "I couldn't safely complete that appointment change. "
                    "Please check with clinic staff."
                    if _language(state) == "en"
                    else "Main appointment tabdeeli mehfooz tareeqe se mukammal "
                    "nahi kar saka. Clinic staff se rabta karein."
                ),
                "handoff_flag": True,
                "pending_action": None,
                "pending_calls": [],
                "awaiting_confirmation": False,
                "confirmed": False,
                "first_turn": False,
            }
        return {
            "user_message": masked_message,
            "messages": [
                *messages,
                _tool_result_message(call_id, name, result),
            ],
            "pending_action": None,
            "awaiting_confirmation": False,
            "confirmed": False,
            "response": "",
            "first_turn": False,
            "tool_steps": _tool_steps(state) + 1,
        }

    def _decline_action(
        self,
        state: AgentState,
        decision: Literal["no", "unclear", "safety_acknowledged"],
    ) -> dict[str, object]:
        if decision == "no":
            if _language(state) == "roman_ur":
                response = "Theek hai, maine appointment mein koi tabdeeli nahi ki."
            else:
                response = "Okay, I haven't changed the appointment."
        elif decision == "safety_acknowledged":
            response = (
                "Shukriya batane ke liye. Aap abhi safe hain; appointment ke liye "
                "dobara request bhej sakte hain."
                if _language(state) == "roman_ur"
                else "Thank you for letting me know. You can make a new appointment "
                "request when ready."
            )
        else:
            response = (
                "Meherbani karke appointment ke liye saaf haan ya nahi kahein."
                if _language(state) == "roman_ur"
                else "Please reply with a clear yes or no. I haven't made any changes."
            )
        return {
            "response": response,
            "pending_action": None,
            "pending_calls": [],
            "awaiting_confirmation": False,
            "confirmed": False,
            "first_turn": False,
        }

    def _output_guard(self, state: AgentState) -> dict[str, object]:
        response = _required_string(state, "response")
        if state.get("first_turn") is True:
            response = f"{conversation_disclaimer(_language(state))} {response}"
        guarded = self._scope_guard.guard_output(
            response,
            _session_id(state),
            _language(state),
        )
        return {"response": guarded.text}

    def _respond(self, state: AgentState) -> dict[str, object]:
        session_id = _session_id(state)
        response = _required_string(state, "response")
        masked_response = mask_pii(response)
        with self._sessions() as session, session.begin():
            conversation = session.get(ConversationSession, session_id)
            if conversation is None:
                raise AgentSessionError("Conversation session does not exist")
            session.add(
                Message(
                    session_id=session_id,
                    role="assistant",
                    content_masked=masked_response,
                )
            )
            session.add(
                AuditLog(
                    session_id=session_id,
                    actor="assistant",
                    action="conversation_response",
                    entity="message",
                    entity_id=None,
                    metadata_json_masked={
                        "intent": state.get("intent", "other"),
                        "handoff": state.get("handoff_flag") is True,
                    },
                )
            )
        return {"response": response}

    def _append_resumed_message(
        self, session_id: UUID, state: AgentState, message: str
    ) -> list[dict[str, object]]:
        with self._sessions() as session, session.begin():
            conversation = session.get(ConversationSession, session_id)
            if conversation is None:
                raise AgentSessionError("Conversation session does not exist")
            if conversation.expires_at <= datetime.now(UTC):
                raise AgentSessionError("Conversation session has expired")
            session.add(
                Message(
                    session_id=session_id,
                    role="user",
                    content_masked=message,
                )
            )
        return [
            *state.get("messages", []),
            {"role": "user", "content": message},
        ]

    def _tool_error_update(
        self,
        state: AgentState,
        call_id: str,
        name: str,
        error_code: str,
        remaining: Sequence[object],
    ) -> dict[str, object]:
        if _tool_steps(state) >= MAX_TOOL_STEPS:
            self._create_ambiguous_handoff(state)
            return {
                "pending_calls": [],
                "handoff_flag": True,
                "response": "I couldn't complete that safely. Clinic staff can help.",
            }
        return {
            "messages": [
                *state.get("messages", []),
                _tool_result_message(call_id, name, {"error": error_code}),
            ],
            "pending_calls": list(remaining),
            "tool_steps": _tool_steps(state) + 1,
        }

    def _create_ambiguous_handoff(self, state: AgentState) -> None:
        self._tools.execute(
            "create_handoff",
            {"reason": "ambiguous"},
            self._tools.context(
                _session_id(state),
                language=_language(state),
            ),
        )

    def _create_knowledge_handoff(self, state: AgentState) -> None:
        self._tools.execute(
            "create_handoff",
            {"reason": "kb_miss"},
            self._tools.context(
                _session_id(state),
                language=_language(state),
            ),
        )

    @staticmethod
    def _after_emergency(state: AgentState) -> Literal["stop", "continue"]:
        return "stop" if state.get("emergency_flag") is True else "continue"

    @staticmethod
    def _after_scope(state: AgentState) -> Literal["stop", "continue"]:
        return "stop" if state.get("handoff_flag") is True else "continue"

    @staticmethod
    def _after_intent(state: AgentState) -> Literal["direct", "agent"]:
        return "direct" if state.get("intent") == "greeting" else "agent"

    @staticmethod
    def _after_agent_step(
        state: AgentState,
    ) -> Literal["confirm", "tool", "respond"]:
        if state.get("awaiting_confirmation") is True:
            return "confirm"
        if state.get("pending_calls"):
            return "tool"
        return "respond"

    @staticmethod
    def _after_dispatch(
        state: AgentState,
    ) -> Literal["confirm", "tool", "agent", "respond"]:
        if state.get("awaiting_confirmation") is True:
            return "confirm"
        if state.get("pending_calls"):
            return "tool"
        if state.get("response"):
            return "respond"
        return "agent"

    @staticmethod
    def _after_confirmation(
        state: AgentState,
    ) -> Literal["tool", "agent", "respond", "confirm"]:
        if state.get("awaiting_confirmation") is True:
            return "confirm"
        if state.get("handoff_flag") is True or state.get("response"):
            return "respond"
        if state.get("pending_calls"):
            return "tool"
        return "agent"


def _session_id(state: AgentState) -> UUID:
    value = state.get("session_id")
    if not isinstance(value, str):
        raise AgentSessionError("Conversation session ID is missing")
    try:
        return UUID(value)
    except ValueError as exc:
        raise AgentSessionError("Conversation session ID is invalid") from exc


def _required_string(state: AgentState, key: str) -> str:
    value = state.get(key)
    if not isinstance(value, str):
        raise AgentSessionError(f"Conversation state field {key} is missing")
    return value


def _required_mapping_string(value: Mapping[str, object], key: str) -> str:
    field_value = value.get(key)
    if not isinstance(field_value, str) or not field_value:
        raise AgentSessionError(f"Conversation tool field {key} is invalid")
    return field_value


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise AgentSessionError(f"{label} is invalid")
    return cast(Mapping[str, object], value)


def _language(state: AgentState) -> Language:
    language = state.get("language")
    return language if language in {"en", "roman_ur"} else "en"


def _tool_steps(state: AgentState) -> int:
    value = state.get("tool_steps", 0)
    return value if isinstance(value, int) and value >= 0 else 0


def _tool_result_message(
    call_id: str, name: str, result: Mapping[str, object]
) -> dict[str, object]:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "content": json.dumps(dict(result), separators=(",", ":"), default=str),
    }


def _detect_language(message: str, existing: str) -> Language:
    words = set(re.findall(r"[a-z']+", message.casefold()))
    if words & _ROMAN_UR_MARKERS:
        return "roman_ur"
    return "roman_ur" if existing.casefold() in {"roman_ur", "ur", "ur-pk"} else "en"


def _route_intent(message: str) -> Intent:
    normalized = message.casefold()
    if re.fullmatch(
        r"[\W_]*(?:hello|hi|hey|salam|assalam(?:[- ]o[- ]alaikum)?)[\W_]*",
        normalized,
    ):
        return "greeting"
    if any(term in normalized for term in ("cancel", "cancellation", "radd")):
        return "cancel"
    if any(
        term in normalized for term in ("reschedule", "change appointment", "badal")
    ):
        return "reschedule"
    if any(term in normalized for term in ("book", "appointment", "booking")):
        return "book"
    if any(term in normalized for term in ("doctor", "specialty", "specialist")):
        return "find_doctor"
    if any(
        term in normalized
        for term in (
            "address",
            "location",
            "direction",
            "timing",
            "opening hours",
            "hours",
            "weekend",
            "parking",
            "payment",
            "fee",
            "fees",
            "how much",
            "cost",
            "bring",
            "prepare",
            "privacy",
            "policy",
            "auqaat",
            "pata",
            "waqt",
            "paisa",
            "raasta",
        )
    ):
        return "clinic_info"
    if any(term in normalized for term in ("slot", "availability", "available")):
        return "check_slots"
    if "clinic" in normalized:
        return "clinic_info"
    return "other"


def _confirmation_decision(message: str) -> Literal["yes", "no", "unclear"]:
    normalized = _CONFIRMATION_PUNCTUATION.sub("", message.casefold()).strip()
    normalized = " ".join(normalized.split())
    if normalized in _NEGATIVE:
        return "no"
    if normalized in _AFFIRMATIVE:
        return "yes"
    return "unclear"


def _has_citation(response: str, retrieved_docs: object) -> bool:
    if not isinstance(retrieved_docs, list):
        return False
    return any(
        isinstance(document, Mapping)
        and isinstance(document.get("title"), str)
        and f"[{document['title']}]" in response
        for document in retrieved_docs
    )


def _localized_knowledge_handoff(language: Language) -> str:
    if language == "roman_ur":
        return "Yeh maloomat dastiyab nahi. Main clinic staff se rabta karwa raha hoon."
    return (
        "I couldn't verify that from approved clinic information, so I've asked "
        "clinic staff to help."
    )

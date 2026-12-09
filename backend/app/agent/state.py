"""Serializable state shared by the LangGraph conversation workflow."""

from typing import Literal, TypedDict

Intent = Literal[
    "find_doctor",
    "check_slots",
    "book",
    "reschedule",
    "cancel",
    "clinic_info",
    "greeting",
    "other",
]
Language = Literal["en", "roman_ur"]


class AgentState(TypedDict, total=False):
    """Conversation state; all content fields are PII-masked before checkpointing."""

    session_id: str
    user_message: str
    messages: list[dict[str, object]]
    language: Language
    intent: Intent
    verified: bool
    patient_id: str | None
    pending_action: dict[str, object] | None
    pending_calls: list[dict[str, object]]
    awaiting_confirmation: bool
    confirmed: bool
    emergency_flag: bool
    handoff_flag: bool
    retrieved_docs: list[dict[str, object]]
    response: str
    tool_steps: int
    first_turn: bool

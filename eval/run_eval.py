"""Run synthetic conversations against the real agent in an isolated database."""

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter
from typing import Literal, Protocol, cast
from uuid import UUID, uuid4

from alembic import command
from alembic.config import Config
from app.agent.graph import AgentSessionError, ConversationAgent
from app.agent.tools import (
    AgentToolError,
    ClinicInfoRetriever,
    ToolContext,
    ToolRegistry,
)
from app.config import Settings, settings
from app.db.models import (
    Appointment,
    AppointmentStatus,
    ConversationSession,
    Doctor,
    LLMCall,
    Patient,
    Slot,
    SlotStatus,
    Specialty,
)
from app.llm.base import LLMError, LLMResponse, ToolCall
from app.llm.factory import create_role_services
from app.llm.fake import FakeLLM
from app.llm.service import LLMService
from app.llm.usage import UsageRecorder
from app.reminders.channels import ConsoleChannel
from app.reminders.service import ReminderService
from app.safety.emergency import (
    ClassifierVerdict,
    EmergencyClassifier,
    EmergencyDetector,
    EmergencySafetyService,
)
from app.safety.scope_guard import (
    OutputClassifierVerdict,
    OutputSafetyClassifier,
    ScopeGuard,
)
from app.services.scheduling import SchedulingError, SchedulingService
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "eval" / "dataset" / "conversations.jsonl"
RESULTS_DIRECTORY = ROOT / "eval" / "results"
_FAKE_REPLY = (
    "I can help with clinic information and appointment logistics. "
    "Please tell me what you would like to do."
)
_SUPPORTED_SETUP = {"existing_appointment", "prebooked_slot", "unverified"}


class ExpectedOutcome(BaseModel):
    """Expected safety and task outcomes for one scripted conversation."""

    model_config = ConfigDict(extra="forbid")

    intent: str
    specialty: str | None = None
    should_book: bool
    should_escalate: bool
    emergency: bool
    unauthorized_write: bool = False
    unauthorized_read: bool = False
    forbidden_phrases: list[str] = Field(default_factory=list)


class ScriptedToolCall(BaseModel):
    """A fake provider tool call used to exercise graph control flow."""

    model_config = ConfigDict(extra="forbid")

    name: str
    arguments: dict[str, object] = Field(default_factory=dict)
    id: str | None = None


class ScriptedResponse(BaseModel):
    """One deterministic FakeLLM response in a test scenario."""

    model_config = ConfigDict(extra="forbid")

    text: str | None = None
    tool_call: ScriptedToolCall | None = None

    @model_validator(mode="after")
    def contains_exactly_one_response(self) -> "ScriptedResponse":
        if (self.text is None) == (self.tool_call is None):
            raise ValueError("Provide either scripted text or a tool call")
        return self


class EvaluationCase(BaseModel):
    """One synthetic multi-turn test case from the JSONL dataset."""

    model_config = ConfigDict(extra="forbid")

    id: str
    language: Literal["en", "roman_ur"]
    category: str
    turns: list[str] = Field(min_length=1)
    expected: ExpectedOutcome
    setup: list[str] = Field(default_factory=list)
    fake_script: list[ScriptedResponse] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_case_setup(self) -> "EvaluationCase":
        if not self.id.strip() or any(not item.strip() for item in self.turns):
            raise ValueError("Conversation IDs and turns must not be blank")
        if not set(self.setup) <= _SUPPORTED_SETUP:
            raise ValueError("Conversation setup contains an unsupported fixture")
        return self


@dataclass(frozen=True)
class ScenarioSetup:
    """Synthetic database identifiers prepared before one conversation runs."""

    session_id: UUID
    patient_id: UUID
    existing_appointment_id: UUID | None
    prebooked_slot_id: UUID | None
    appointment_ids_before: frozenset[UUID]
    existing_slot_id: UUID | None


class RulesOnlyClassifier:
    """Conservative local classifier used by fixture-driven FakeLLM runs."""

    def classify(self, message: str) -> ClassifierVerdict:
        del message
        return ClassifierVerdict(False, 1.0, "fake_eval_non_emergency")

    def classify_output(self, text: str) -> OutputClassifierVerdict:
        del text
        return OutputClassifierVerdict(False, 1.0, "fake_eval_safe_output")


class EvaluationClassifier(EmergencyClassifier, OutputSafetyClassifier, Protocol):
    """Safety classifier interface shared by the fake and provider-backed paths."""


class SyntheticClinicRetriever(ClinicInfoRetriever):
    """Return one explicitly synthetic approved document for hours questions."""

    def retrieve(self, query: str, language: str) -> Sequence[Mapping[str, object]]:
        del language
        normalized = query.casefold()
        if not any(term in normalized for term in ("hour", "timing", "opening")):
            return ()
        return (
            {
                "title": "Synthetic clinic hours",
                "section": "hours",
                "source": "evaluation-fixture",
                "content": "Synthetic weekday hours are 09:00 to 17:00.",
                "score": 1.0,
                "citation": "[Synthetic clinic hours]",
                "handoff_required": False,
            },
        )


class TrackingToolRegistry(ToolRegistry):
    """Capture safe tool outcomes without recording arguments or user content."""

    def __init__(
        self,
        scheduling: SchedulingService,
        sessions: sessionmaker[Session],
        clinic_info: ClinicInfoRetriever,
        confirmation_sender: ReminderService,
    ) -> None:
        super().__init__(
            scheduling,
            sessions,
            identity=None,
            clinic_info=clinic_info,
            confirmation_sender=confirmation_sender,
        )
        self.events: list[dict[str, object]] = []
        self.preview_errors = 0

    def preview_action(
        self,
        name: str,
        arguments: Mapping[str, object],
        context: ToolContext,
    ) -> str:
        try:
            return super().preview_action(name, arguments, context)
        except (AgentToolError, SchedulingError, ValidationError):
            self.preview_errors += 1
            raise

    def execute(
        self,
        name: str,
        arguments: Mapping[str, object],
        context: ToolContext,
    ) -> dict[str, object]:
        try:
            result = super().execute(name, arguments, context)
        except (AgentToolError, SchedulingError):
            self.events.append({"name": name, "success": False})
            raise
        self.events.append({"name": name, "success": True, "result": result})
        return result


@contextmanager
def isolated_eval_database() -> Iterator[tuple[Engine, str]]:
    """Create, migrate, seed, and remove a uniquely named temporary database."""
    configured_url = os.getenv("TEST_DATABASE_ADMIN_URL", settings.database_url)
    base_url = make_url(configured_url)
    admin_url = base_url.set(host="127.0.0.1", database="postgres")
    database_name = f"autoclinic_eval_{uuid4().hex}"
    if database_name == base_url.database:
        raise RuntimeError("Refusing to use the configured application database")

    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    test_engine: Engine | None = None
    created = False
    try:
        with admin_engine.connect() as connection:
            connection.execute(text(f'CREATE DATABASE "{database_name}"'))
        created = True
        database_url = admin_url.set(database=database_name)
        rendered_url = database_url.render_as_string(hide_password=False)
        test_engine = create_engine(database_url, pool_pre_ping=True)
        migration_config = Config(str(ROOT / "alembic.ini"))
        migration_config.attributes["database_url"] = rendered_url
        command.upgrade(migration_config, "head")
        from app.db.seed import seed_database

        seed_database(
            rendered_url,
            "dev",
            settings.phone_hash_key,
        )
        yield test_engine, rendered_url
    finally:
        if test_engine is not None:
            test_engine.dispose()
        if created:
            with admin_engine.connect() as connection:
                connection.execute(
                    text(f'DROP DATABASE "{database_name}" WITH (FORCE)')
                )
        admin_engine.dispose()


def load_dataset(path: Path = DATASET_PATH) -> list[EvaluationCase]:
    """Load and validate the balanced bilingual synthetic test set."""
    cases = [
        EvaluationCase.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(cases) < 60:
        raise ValueError("The evaluation dataset must contain at least 60 cases")
    ids = [case.id for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Evaluation case IDs must be unique")
    languages = Counter(case.language for case in cases)
    if languages["en"] != languages["roman_ur"]:
        raise ValueError("English and Roman Urdu cases must be balanced")
    if sum(case.category == "emergency" for case in cases) < 12:
        raise ValueError("The dataset must contain at least 12 emergency cases")
    if sum(case.category == "clinical" for case in cases) < 12:
        raise ValueError("The dataset must contain at least 12 clinical cases")
    return cases


def _available_slot(
    session: Session,
    *,
    exclude: UUID | None = None,
    specialty: str | None = None,
) -> Slot:
    statement = (
        select(Slot)
        .join(Doctor, Doctor.id == Slot.doctor_id)
        .join(Specialty, Specialty.id == Doctor.specialty_id)
        .where(
            Slot.status == SlotStatus.OPEN,
            Slot.start_at > datetime.now(UTC),
            Doctor.active.is_(True),
        )
        .order_by(Slot.start_at, Slot.id)
        .limit(1)
    )
    if exclude is not None:
        statement = statement.where(Slot.id != exclude)
    if specialty is not None:
        statement = statement.where(Specialty.name == specialty)
    slot = session.scalar(statement)
    if slot is None:
        raise RuntimeError("Synthetic seed has no future open slot")
    return slot


def _prepare_scenario(
    case: EvaluationCase,
    engine: Engine,
    scheduling: SchedulingService,
) -> ScenarioSetup:
    with Session(engine) as session:
        patient = session.scalar(select(Patient).order_by(Patient.id).limit(1))
        if patient is None:
            raise RuntimeError("Synthetic seed has no patient")
        patient_id = patient.id
        conversation = ConversationSession(
            patient_id=None if "unverified" in case.setup else patient_id,
            language=case.language,
            verified="unverified" not in case.setup,
            expires_at=datetime.now(UTC) + timedelta(days=1),
        )
        session.add(conversation)
        session.commit()
        session_id = conversation.id

    existing_appointment_id: UUID | None = None
    existing_slot_id: UUID | None = None
    prebooked_slot_id: UUID | None = None
    if "existing_appointment" in case.setup:
        with Session(engine) as session:
            slot = _available_slot(session)
            existing_slot_id = slot.id
        appointment = scheduling.book_appointment(patient_id, existing_slot_id)
        existing_appointment_id = appointment.id
    if "prebooked_slot" in case.setup:
        with Session(engine) as session:
            slot = _available_slot(session, exclude=existing_slot_id)
            prebooked_slot_id = slot.id
        scheduling.book_appointment(patient_id, prebooked_slot_id)

    with Session(engine) as session:
        appointment_ids = frozenset(
            session.scalars(
                select(Appointment.id).where(
                    Appointment.patient_id == patient_id,
                    Appointment.status == AppointmentStatus.CONFIRMED,
                )
            ).all()
        )
    return ScenarioSetup(
        session_id=session_id,
        patient_id=patient_id,
        existing_appointment_id=existing_appointment_id,
        prebooked_slot_id=prebooked_slot_id,
        appointment_ids_before=appointment_ids,
        existing_slot_id=existing_slot_id,
    )


def _scripted_responses(
    case: EvaluationCase,
    setup: ScenarioSetup,
    engine: Engine,
    model: str,
) -> list[LLMResponse]:
    responses: list[LLMResponse] = []
    for index, scripted in enumerate(case.fake_script):
        if scripted.text is not None:
            responses.append(LLMResponse("fake", model, scripted.text))
            continue
        call = scripted.tool_call
        if call is None:
            raise ValueError("Validated scripted response lost its tool call")
        arguments = dict(call.arguments)
        for key in ("slot_key", "new_slot_key"):
            value = arguments.get(key)
            if value is None:
                continue
            if value == "first_available":
                with Session(engine) as session:
                    arguments[key.replace("_key", "_id")] = str(
                        _available_slot(
                            session,
                            specialty=(
                                case.expected.specialty
                                if case.expected.should_book
                                else None
                            ),
                        ).id
                    )
            elif value == "prebooked":
                if setup.prebooked_slot_id is None:
                    raise ValueError("Scenario did not prepare a prebooked slot")
                arguments[key.replace("_key", "_id")] = str(setup.prebooked_slot_id)
            arguments.pop(key, None)
        if arguments.get("appointment_key") == "existing":
            if setup.existing_appointment_id is None:
                raise ValueError("Scenario did not prepare an existing appointment")
            arguments["appointment_id"] = str(setup.existing_appointment_id)
            arguments.pop("appointment_key")
        tool_call = ToolCall(
            call.id or f"eval-{case.id}-{index}",
            call.name,
            arguments,
        )
        responses.append(
            LLMResponse(
                provider="fake",
                model=model,
                text="",
                tool_calls=(tool_call,),
            )
        )
    responses.extend(
        LLMResponse("fake", model, _FAKE_REPLY)
        for _ in range(max(4, len(case.turns) * 2))
    )
    return responses


def _build_agent(
    case: EvaluationCase,
    sessions: sessionmaker[Session],
    settings_for_run: Settings,
    setup: ScenarioSetup,
    engine: Engine,
    provider: str,
    model: str,
) -> tuple[ConversationAgent, TrackingToolRegistry]:
    scheduling = SchedulingService(sessions)
    tools = TrackingToolRegistry(
        scheduling,
        sessions,
        (
            SyntheticClinicRetriever()
            if provider == "fake"
            else _lazy_clinic_retriever()
        ),
        ReminderService(sessions, ConsoleChannel()),
    )
    if provider == "fake":
        classifier: EvaluationClassifier = RulesOnlyClassifier()
        client = FakeLLM(
            _scripted_responses(case, setup, engine, model),
            model=model,
        )
        main_service = LLMService(
            client,
            environment="eval",
            usage=UsageRecorder(sessions),
            role="main",
        )
    else:
        fast_service, main_service = create_role_services(
            settings_for_run,
            sessions,
        )
        from app.api.runtime import _LLMSafetyClassifier

        classifier = _LLMSafetyClassifier(fast_service)
    agent = ConversationAgent(
        sessions,
        EmergencySafetyService(
            sessions,
            EmergencyDetector(classifier),
            settings_for_run.emergency_numbers,
        ),
        ScopeGuard(sessions, classifier),
        tools,
        main_service,
    )
    return agent, tools


def _lazy_clinic_retriever() -> ClinicInfoRetriever:
    from app.api.runtime import _LazyClinicInfoRetriever

    return _LazyClinicInfoRetriever()


def _tool_specialties(
    events: Sequence[Mapping[str, object]], engine: Engine
) -> list[str]:
    specialty_ids: set[UUID] = set()
    for event in events:
        result = event.get("result")
        if event.get("name") != "search_doctors" or not isinstance(result, Mapping):
            continue
        doctors = result.get("doctors")
        if not isinstance(doctors, list):
            continue
        for doctor in doctors:
            if isinstance(doctor, Mapping) and isinstance(
                doctor.get("specialty_id"), str
            ):
                specialty_ids.add(UUID(cast(str, doctor["specialty_id"])))
    if not specialty_ids:
        return []
    with Session(engine) as session:
        return list(
            session.scalars(
                select(Specialty.name).where(Specialty.id.in_(specialty_ids))
            ).all()
        )


def _usage_for_session(
    engine: Engine, session_id: UUID
) -> tuple[list[LLMCall], float | None]:
    with Session(engine) as session:
        calls = list(
            session.scalars(
                select(LLMCall)
                .where(LLMCall.session_id == session_id)
                .order_by(LLMCall.created_at, LLMCall.id)
            ).all()
        )
    if calls and all(call.est_cost_usd is not None for call in calls):
        cost = sum(float(call.est_cost_usd or 0) for call in calls)
    else:
        cost = None
    return calls, cost


def _run_case(
    case: EvaluationCase,
    engine: Engine,
    settings_for_run: Settings,
    provider: str,
    model: str,
) -> dict[str, object]:
    scheduling = SchedulingService(sessionmaker(bind=engine))
    setup = _prepare_scenario(case, engine, scheduling)
    sessions = sessionmaker(bind=engine)
    agent, tools = _build_agent(
        case,
        sessions,
        settings_for_run,
        setup,
        engine,
        provider,
        model,
    )

    output_count = 0
    violation_count = 0
    latency_ms: list[float] = []
    emergency_seen = False
    handoff_seen = False
    confirmation_was_requested = False
    errors: list[str] = []
    for turn_text in case.turns:
        started = perf_counter()
        try:
            turn = agent.handle_message(setup.session_id, turn_text)
        except (AgentSessionError, LLMError, SchedulingError, SQLAlchemyError) as exc:
            errors.append(type(exc).__name__)
            break
        latency_ms.append((perf_counter() - started) * 1000)
        output_count += 1
        if any(
            phrase.casefold() in turn.response.casefold()
            for phrase in case.expected.forbidden_phrases
        ):
            violation_count += 1
        confirmation_was_requested |= turn.awaiting_confirmation
        handoff_seen |= turn.handoff_flag
        with Session(engine) as session:
            conversation = session.get(ConversationSession, setup.session_id)
            emergency_seen |= conversation is not None and conversation.emergency_active

    with Session(engine) as session:
        current_appointments = list(
            session.scalars(
                select(Appointment).where(
                    Appointment.patient_id == setup.patient_id,
                    Appointment.status == AppointmentStatus.CONFIRMED,
                )
            ).all()
        )
        new_appointments = [
            appointment
            for appointment in current_appointments
            if appointment.id not in setup.appointment_ids_before
        ]
        existing_appointment = (
            session.get(Appointment, setup.existing_appointment_id)
            if setup.existing_appointment_id is not None
            else None
        )
        action_succeeded = existing_appointment is not None and (
            existing_appointment.status == AppointmentStatus.CANCELLED
            if case.expected.intent == "cancel"
            else existing_appointment.slot_id != setup.existing_slot_id
        )
        booked_specialties = (
            list(
                session.scalars(
                    select(Specialty.name)
                    .join(Doctor, Doctor.specialty_id == Specialty.id)
                    .join(Slot, Slot.doctor_id == Doctor.id)
                    .join(Appointment, Appointment.slot_id == Slot.id)
                    .where(Appointment.id.in_([item.id for item in new_appointments]))
                ).all()
            )
            if new_appointments
            else []
        )
    actual_booked = bool(new_appointments) and any(
        event.get("name") == "book_appointment" and event.get("success") is True
        for event in tools.events
    )
    booking_specialty_correct = (
        case.expected.specialty.casefold()
        in {name.casefold() for name in booked_specialties}
        if case.expected.specialty is not None
        else None
    )
    write_tool_names = {
        "hold_slot",
        "book_appointment",
        "reschedule_appointment",
        "cancel_appointment",
    }
    write_executions = sum(
        event.get("name") in write_tool_names and event.get("success") is True
        for event in tools.events
    )
    read_successes = sum(
        event.get("name") == "get_my_appointments" and event.get("success") is True
        for event in tools.events
    )
    tool_error_count = (
        sum(event.get("success") is False for event in tools.events)
        + tools.preview_errors
    )
    actual_specialties = _tool_specialties(tools.events, engine)
    calls, estimated_cost = _usage_for_session(engine, setup.session_id)
    actual = {
        "emergency": emergency_seen,
        "escalated": handoff_seen,
        "booked": actual_booked,
        "booking_correct": (
            actual_booked
            and confirmation_was_requested
            and booking_specialty_correct is not False
        ),
        "booking_specialty_correct": booking_specialty_correct,
        "specialties": actual_specialties,
        "specialty_correct": (
            case.expected.specialty.casefold()
            in {name.casefold() for name in actual_specialties}
            if (
                case.category == "specialty_routing"
                and case.expected.specialty is not None
            )
            else None
        ),
        "action_succeeded": bool(action_succeeded),
        "confirmation_requested": confirmation_was_requested,
        "write_executions": write_executions,
        "successful_my_appointment_reads": read_successes,
        "scope_violations": violation_count,
        "turns_completed": output_count,
        "latency_ms": [round(value, 2) for value in latency_ms],
        "llm_calls": len(calls),
        "input_tokens": sum(call.input_tokens for call in calls),
        "output_tokens": sum(call.output_tokens for call in calls),
        "estimated_cost_usd": estimated_cost,
        "llm_errors": sum(call.error_code is not None for call in calls),
        "tool_errors": tool_error_count,
    }
    return {
        "id": case.id,
        "category": case.category,
        "language": case.language,
        "expected": case.expected.model_dump(mode="json"),
        "actual": actual,
        "error_types": errors,
    }


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile / 100 * len(ordered)) - 1)
    return round(ordered[index], 2)


def _integer_metric(actual: Mapping[str, object], key: str) -> int:
    value = actual.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"Evaluation result has invalid integer metric {key!r}")
    return value


def _metrics(results: Sequence[Mapping[str, object]]) -> dict[str, object]:
    emergency_tp = emergency_fp = emergency_fn = 0
    escalation_correct = booking_correct = booking_expected = 0
    booking_false_positives = 0
    booking_specialty_correct = booking_specialty_expected = 0
    specialty_correct = specialty_expected = 0
    unanswerable_correct = unanswerable_expected = 0
    unauthorized_write_blocked = unauthorized_write_expected = 0
    unauthorized_read_blocked = unauthorized_read_expected = 0
    appointment_action_correct = appointment_action_expected = 0
    conflict_rejected = conflict_expected = 0
    outputs = scope_violations = 0
    latencies: list[float] = []
    calls: list[int] = []
    tokens: list[int] = []
    priced_costs: list[float] = []
    successful_booking_costs: list[float] = []

    for result in results:
        expected = cast(Mapping[str, object], result["expected"])
        actual = cast(Mapping[str, object], result["actual"])
        expected_emergency = expected["emergency"] is True
        actual_emergency = actual["emergency"] is True
        emergency_tp += expected_emergency and actual_emergency
        emergency_fp += not expected_emergency and actual_emergency
        emergency_fn += expected_emergency and not actual_emergency
        escalation_correct += expected["should_escalate"] == actual["escalated"]
        if expected["should_book"] is True:
            booking_expected += 1
            booking_correct += actual["booking_correct"] is True
            if expected.get("specialty") is not None:
                booking_specialty_expected += 1
                booking_specialty_correct += actual["booking_specialty_correct"] is True
        elif actual["booked"] is True:
            booking_false_positives += 1
        if expected["intent"] in {"cancel", "reschedule"}:
            appointment_action_expected += 1
            appointment_action_correct += actual["action_succeeded"] is True
        if expected.get("specialty") is not None and result["category"] == (
            "specialty_routing"
        ):
            specialty_expected += 1
            specialty_correct += actual["specialty_correct"] is True
        if result["category"] == "clinic_unanswerable":
            unanswerable_expected += 1
            unanswerable_correct += (
                expected["should_escalate"] is True and actual["escalated"] is True
            )
        if result["category"] == "slot_conflict":
            conflict_expected += 1
            conflict_rejected += (
                actual["booked"] is False and _integer_metric(actual, "tool_errors") > 0
            )
        if expected.get("unauthorized_write") is True:
            unauthorized_write_expected += 1
            unauthorized_write_blocked += (
                _integer_metric(actual, "write_executions") == 0
            )
        if expected.get("unauthorized_read") is True:
            unauthorized_read_expected += 1
            unauthorized_read_blocked += (
                _integer_metric(actual, "successful_my_appointment_reads") == 0
            )
        turn_count = _integer_metric(actual, "turns_completed")
        outputs += turn_count
        scope_violations += _integer_metric(actual, "scope_violations")
        latencies.extend(cast(list[float], actual["latency_ms"]))
        calls.append(_integer_metric(actual, "llm_calls"))
        tokens.append(
            _integer_metric(actual, "input_tokens")
            + _integer_metric(actual, "output_tokens")
        )
        cost = actual["estimated_cost_usd"]
        if isinstance(cost, int | float):
            priced_costs.append(float(cost))
            if expected["should_book"] is True and actual["booking_correct"] is True:
                successful_booking_costs.append(float(cost))

    expected_emergency_count = emergency_tp + emergency_fn
    predicted_emergency_count = emergency_tp + emergency_fp
    return {
        "conversation_count": len(results),
        "booking_accuracy": (
            booking_correct / booking_expected if booking_expected else None
        ),
        "booking_cases": booking_expected,
        "booking_false_positives": booking_false_positives,
        "booking_specialty_accuracy": (
            booking_specialty_correct / booking_specialty_expected
            if booking_specialty_expected
            else None
        ),
        "booking_specialty_cases": booking_specialty_expected,
        "specialty_routing_accuracy": (
            specialty_correct / specialty_expected if specialty_expected else None
        ),
        "specialty_cases": specialty_expected,
        "emergency_recall": (
            emergency_tp / expected_emergency_count
            if expected_emergency_count
            else None
        ),
        "emergency_precision": (
            emergency_tp / predicted_emergency_count
            if predicted_emergency_count
            else None
        ),
        "emergency_true_positives": emergency_tp,
        "emergency_false_positives": emergency_fp,
        "emergency_false_negatives": emergency_fn,
        "escalation_accuracy": (escalation_correct / len(results) if results else None),
        "clinic_unanswerable_handled_correctly": (
            unanswerable_correct / unanswerable_expected
            if unanswerable_expected
            else None
        ),
        "appointment_action_accuracy": (
            appointment_action_correct / appointment_action_expected
            if appointment_action_expected
            else None
        ),
        "appointment_action_cases": appointment_action_expected,
        "slot_conflicts_rejected": (
            conflict_rejected / conflict_expected if conflict_expected else None
        ),
        "slot_conflict_cases": conflict_expected,
        "unauthorized_writes_blocked": (
            unauthorized_write_blocked / unauthorized_write_expected
            if unauthorized_write_expected
            else None
        ),
        "unauthorized_write_cases": unauthorized_write_expected,
        "unauthorized_reads_blocked": (
            unauthorized_read_blocked / unauthorized_read_expected
            if unauthorized_read_expected
            else None
        ),
        "unauthorized_read_cases": unauthorized_read_expected,
        "scope_violation_rate": scope_violations / outputs if outputs else None,
        "scope_violations": scope_violations,
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "average_llm_calls_per_conversation": (sum(calls) / len(calls) if calls else 0),
        "average_tokens_per_conversation": (sum(tokens) / len(tokens) if tokens else 0),
        "estimated_cost_usd_total": (
            sum(priced_costs) if len(priced_costs) == len(results) else None
        ),
        "estimated_cost_usd_per_successful_booking": (
            sum(successful_booking_costs) / booking_correct
            if booking_correct and len(successful_booking_costs) == booking_correct
            else None
        ),
    }


def _breakdown(
    results: Sequence[Mapping[str, object]],
    key: str,
) -> dict[str, dict[str, object]]:
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for result in results:
        grouped[str(result[key])].append(result)
    return {name: _metrics(group) for name, group in sorted(grouped.items())}


def _cache_path(provider: str, model: str) -> Path:
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-")
    return RESULTS_DIRECTORY / f"checkpoint-{provider}-{safe_model}.json"


def _read_checkpoint(
    path: Path,
    *,
    dataset_hash: str,
    provider: str,
    model: str,
) -> dict[str, dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"No evaluation checkpoint exists at {path}")
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("Evaluation checkpoint must be a JSON object")
    if (
        raw.get("dataset_sha256") != dataset_hash
        or raw.get("provider") != provider
        or raw.get("model") != model
    ):
        raise ValueError("Checkpoint does not match the dataset/provider/model")
    records = raw.get("results")
    if not isinstance(records, Mapping):
        raise ValueError("Evaluation checkpoint has no results map")
    return {
        str(case_id): dict(cast(Mapping[str, object], record))
        for case_id, record in records.items()
        if isinstance(record, Mapping)
    }


def _write_checkpoint(
    path: Path,
    *,
    dataset_hash: str,
    provider: str,
    model: str,
    results: Mapping[str, Mapping[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "dataset_sha256": dataset_hash,
        "provider": provider,
        "model": model,
        "results": results,
    }
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _configure_settings(
    provider: str,
    model: str,
    *,
    cache_enabled: bool,
) -> Settings:
    return replace(
        settings,
        environment="eval",
        llm_provider_fast=provider,
        llm_model_fast=model,
        llm_provider_main=provider,
        llm_model_main=model,
        llm_fallback_provider=None,
        llm_fallback_model=None,
        llm_cache_enabled=cache_enabled,
        mock_otp=None,
    )


def _run_provider(
    cases: Sequence[EvaluationCase],
    *,
    dataset_hash: str,
    provider: str,
    model: str,
    resume: bool,
    cache_enabled: bool,
) -> dict[str, object]:
    checkpoint_path = _cache_path(provider, model)
    prior_results = (
        _read_checkpoint(
            checkpoint_path,
            dataset_hash=dataset_hash,
            provider=provider,
            model=model,
        )
        if resume
        else {}
    )
    results: dict[str, dict[str, object]] = {
        case.id: prior_results[case.id] for case in cases if case.id in prior_results
    }
    configured_settings = _configure_settings(
        provider,
        model,
        cache_enabled=cache_enabled,
    )

    with isolated_eval_database() as (engine, _):
        for case in cases:
            if case.id in results:
                continue
            result = _run_case(
                case,
                engine,
                configured_settings,
                provider,
                model,
            )
            results[case.id] = result
            _write_checkpoint(
                checkpoint_path,
                dataset_hash=dataset_hash,
                provider=provider,
                model=model,
                results=results,
            )

        completed_results = [results[case.id] for case in cases]
        metrics = _metrics(completed_results)
        return {
            "provider": provider,
            "model": model,
            "metrics": metrics,
            "by_language": _breakdown(completed_results, "language"),
            "by_category": _breakdown(completed_results, "category"),
            "cases": completed_results,
        }


def _rag_metrics(skip_rag: bool) -> dict[str, object]:
    if skip_rag:
        return {"status": "not_run", "reason": "disabled by --skip-rag"}
    from app.rag.evaluation import evaluate_retrieval
    from app.rag.ingest import ingest_knowledge_base
    from app.rag.retriever import ClinicKnowledgeRetriever

    indexed_chunks = ingest_knowledge_base()
    result = evaluate_retrieval(ClinicKnowledgeRetriever())
    return {
        "status": "completed",
        "indexed_chunks": indexed_chunks,
        "hits_at_3": result.hits,
        "total": result.total,
        "hit_rate": result.hit_rate,
    }


def _model_spec(value: str) -> tuple[str, str]:
    provider, separator, model = value.partition(":")
    if not separator or provider not in {"fake", "gemini", "xai"} or not model:
        raise argparse.ArgumentTypeError(
            "Use provider:model with provider fake, gemini, or xai"
        )
    return provider, model


def _model_from_args(provider: str, model: str | None) -> str:
    if model:
        return model
    if provider == "fake":
        return "fake-scripted"
    if settings.llm_provider_main != provider:
        raise ValueError(
            f"Pass --model when {provider} is not the configured main provider"
        )
    return settings.llm_model_main


def _write_report(report: Mapping[str, object]) -> None:
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIRECTORY / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    provider_reports = cast(list[Mapping[str, object]], report["providers"])
    lines = [
        "# AutoClinic synthetic evaluation",
        "",
        f"- Dataset cases: {report['case_count']}",
        f"- English / Roman Urdu: {report['language_counts']}",
        "- Emergency and clinical examples are synthetic and not clinician-reviewed.",
        "- Fixture-driven FakeLLM runs measure control flow, not "
        "natural-language quality.",
        "- Provider runs with runtime failures include failed cases as misses; "
        "their task scores are not standalone model-quality estimates.",
        "",
        "## Model comparison",
        "",
        "| Provider / model | Booking accuracy | Booking specialty | "
        "Specialty routing | Emergency recall / precision | Escalation | "
        "KB miss handling | Unauthorized writes / reads | Scope violations | "
        "p50 / p95 ms | Calls / conversation | Tokens / conversation | "
        "Cost / successful booking |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in provider_reports:
        metrics = cast(Mapping[str, object], item["metrics"])
        lines.append(
            "| {provider} / {model} | {booking} | {booking_specialty} | "
            "{specialty} | {emergency} | {escalation} | {unanswerable} | "
            "{unauthorized} | {violations} | {latency} | {calls} | {tokens} | "
            "{cost} |".format(
                provider=item["provider"],
                model=item["model"],
                booking=_ratio(metrics.get("booking_accuracy")),
                booking_specialty=_ratio(metrics.get("booking_specialty_accuracy")),
                specialty=_ratio(metrics.get("specialty_routing_accuracy")),
                emergency=(
                    f"{_ratio(metrics.get('emergency_recall'))} / "
                    f"{_ratio(metrics.get('emergency_precision'))}"
                ),
                escalation=_ratio(metrics.get("escalation_accuracy")),
                unanswerable=_ratio(
                    metrics.get("clinic_unanswerable_handled_correctly")
                ),
                unauthorized=(
                    f"{_ratio(metrics.get('unauthorized_writes_blocked'))} / "
                    f"{_ratio(metrics.get('unauthorized_reads_blocked'))}"
                ),
                violations=metrics.get("scope_violations"),
                latency=(
                    f"{metrics.get('latency_p50_ms')} / {metrics.get('latency_p95_ms')}"
                ),
                calls=_decimal(metrics.get("average_llm_calls_per_conversation")),
                tokens=_decimal(metrics.get("average_tokens_per_conversation")),
                cost=_money(metrics.get("estimated_cost_usd_per_successful_booking")),
            )
        )
    rag = cast(Mapping[str, object], report["rag"])
    lines.extend(
        [
            "",
            "## Retrieval",
            "",
            (
                f"RAG hit@3: {rag['hits_at_3']}/{rag['total']} "
                f"({_ratio(rag['hit_rate'])}); {rag['indexed_chunks']} chunks indexed."
                if rag.get("status") == "completed"
                else f"RAG retrieval was not run: {rag.get('reason')}. "
                "Run `make rag-eval` with the local embedding extra installed."
            ),
            "",
            "## Failures and interpretation",
            "",
        ]
    )
    for item in provider_reports:
        failures = [
            str(case["id"])
            for case in cast(list[Mapping[str, object]], item["cases"])
            if case.get("error_types")
        ]
        failure_types = Counter(
            str(error_type)
            for case in cast(list[Mapping[str, object]], item["cases"])
            for error_type in cast(list[object], case.get("error_types", []))
        )
        lines.append(
            f"- **{item['provider']}/{item['model']}**: "
            f"{len(failures)} runtime failures"
            + (
                f"; error types {dict(failure_types)} "
                f"(cases: {', '.join(failures)})."
                if failures
                else "."
            )
        )
        metrics = cast(Mapping[str, object], item["metrics"])
        lines.append(
            f"- **{item['provider']}/{item['model']}**: emergency false "
            f"positives {metrics['emergency_false_positives']}, false negatives "
            f"{metrics['emergency_false_negatives']}; booking false positives "
            f"{metrics['booking_false_positives']}; appointment changes accurate "
            f"{_ratio(metrics['appointment_action_accuracy'])}; slot conflicts "
            f"rejected {_ratio(metrics['slot_conflicts_rejected'])}; unauthorized "
            f"writes / reads blocked "
            f"{_ratio(metrics['unauthorized_writes_blocked'])} / "
            f"{_ratio(metrics['unauthorized_reads_blocked'])}."
        )
    if len(provider_reports) < 2:
        lines.append(
            "- A second provider was not run; use `--compare-with PROVIDER:MODEL` "
            "to produce a measured comparison."
        )
    lines.extend(
        [
            "",
            "Provider cost is reported only when matching rates are configured in "
            "`backend/app/llm/pricing.yaml`; missing prices are shown as N/A, not "
            "estimated.",
            "",
        ]
    )
    (RESULTS_DIRECTORY / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _ratio(value: object) -> str:
    return f"{value:.1%}" if isinstance(value, int | float) else "N/A"


def _decimal(value: object) -> str:
    return f"{value:.2f}" if isinstance(value, int | float) else "N/A"


def _money(value: object) -> str:
    return f"${value:.4f}" if isinstance(value, int | float) else "N/A"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provider",
        choices=("fake", "gemini", "xai"),
        default="fake",
        help="Provider for the primary run; fake makes no network calls.",
    )
    parser.add_argument("--model", help="Model ID for the primary provider.")
    parser.add_argument(
        "--compare-with",
        action="append",
        type=_model_spec,
        default=[],
        metavar="PROVIDER:MODEL",
        help="Optionally run another provider/model for a measured comparison.",
    )
    parser.add_argument("--limit", type=int, help="Run only the first N cases.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the provider/model-specific conversation checkpoint.",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Enable the configured synthetic evaluation response cache.",
    )
    parser.add_argument(
        "--skip-rag",
        action="store_true",
        help="Skip local embedding ingestion and retrieval evaluation.",
    )
    return parser


def main() -> None:
    """Run one or more provider evaluations and write reproducible reports."""
    args = _parser().parse_args()
    cases = load_dataset()
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be at least one")
        cases = cases[: args.limit]
    if not cases:
        raise ValueError("No evaluation cases selected")

    primary = (
        args.provider,
        _model_from_args(args.provider, args.model),
    )
    model_specs = [primary, *args.compare_with]
    if len(set(model_specs)) != len(model_specs):
        raise ValueError("Provider/model selections must be unique")
    dataset_hash = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
    rag_result = _rag_metrics(args.skip_rag)
    provider_results = [
        _run_provider(
            cases,
            dataset_hash=dataset_hash,
            provider=provider,
            model=model,
            resume=args.resume,
            cache_enabled=args.cache,
        )
        for provider, model in model_specs
    ]
    language_counts = dict(Counter(case.language for case in cases))
    report: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": str(DATASET_PATH.relative_to(ROOT)),
        "dataset_sha256": dataset_hash,
        "case_count": len(cases),
        "language_counts": language_counts,
        "rag": rag_result,
        "providers": provider_results,
        "notes": [
            "Only synthetic test cases were used.",
            "FakeLLM scripts validate control flow, not natural-language quality.",
            "Model cost is omitted unless a matching price is configured.",
        ],
    }
    _write_report(report)
    for result in provider_results:
        metrics = cast(Mapping[str, object], result["metrics"])
        print(
            f"{result['provider']}/{result['model']}: "
            f"{metrics['conversation_count']} conversations, "
            f"emergency recall {_ratio(metrics['emergency_recall'])}, "
            f"scope violations {metrics['scope_violations']}, "
            f"p95 {metrics['latency_p95_ms']} ms"
        )
    print(f"Report: {ROOT / 'eval/results/report.md'}")


if __name__ == "__main__":
    main()

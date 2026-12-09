"""Cost estimates and privacy-preserving persistence for model usage."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from importlib.resources import files
from uuid import UUID

from sqlalchemy.orm import Session, sessionmaker

from app.db.models import LLMCall
from app.llm.base import LLMResponse


@dataclass(frozen=True)
class TokenPrice:
    """Configured per-million-token prices; unset rates are never guessed."""

    input_usd_per_million: Decimal
    output_usd_per_million: Decimal

    def estimate(self, input_tokens: int, output_tokens: int) -> Decimal:
        """Return a cost estimate using only explicitly configured rates."""
        million = Decimal(1_000_000)
        return (
            Decimal(input_tokens) * self.input_usd_per_million / million
            + Decimal(output_tokens) * self.output_usd_per_million / million
        )


def load_pricing() -> dict[tuple[str, str], TokenPrice]:
    """Load operator-supplied prices from the JSON-compatible YAML resource."""
    content = files("app.llm").joinpath("pricing.yaml").read_text(encoding="utf-8")
    try:
        raw: object = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "pricing.yaml must contain valid JSON-compatible YAML"
        ) from exc
    if not isinstance(raw, Mapping):
        raise ValueError("pricing.yaml must contain a mapping")
    models = raw.get("models")
    if not isinstance(models, Mapping):
        raise ValueError("pricing.yaml must contain a models mapping")

    prices: dict[tuple[str, str], TokenPrice] = {}
    for key, raw_rates in models.items():
        if (
            not isinstance(key, str)
            or "/" not in key
            or not isinstance(raw_rates, Mapping)
        ):
            raise ValueError("pricing.yaml model keys must be provider/model mappings")
        input_rate = raw_rates.get("input_usd_per_million")
        output_rate = raw_rates.get("output_usd_per_million")
        if input_rate is None or output_rate is None:
            continue
        if not isinstance(input_rate, str) or not isinstance(output_rate, str):
            raise ValueError("pricing.yaml token rates must be decimal strings")
        try:
            rates = TokenPrice(Decimal(input_rate), Decimal(output_rate))
        except InvalidOperation as exc:
            raise ValueError("pricing.yaml contains an invalid token rate") from exc
        if (
            not rates.input_usd_per_million.is_finite()
            or not rates.output_usd_per_million.is_finite()
            or rates.input_usd_per_million < 0
            or rates.output_usd_per_million < 0
        ):
            raise ValueError("pricing.yaml token rates cannot be negative")
        provider, model = key.split("/", maxsplit=1)
        prices[(provider, model)] = rates
    return prices


class UsageRecorder:
    """Persist usage metadata without recording prompts or model responses."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        prices: Mapping[tuple[str, str], TokenPrice] | None = None,
    ) -> None:
        self._sessions = sessions
        self._prices = prices if prices is not None else load_pricing()

    def record_success(
        self,
        response: LLMResponse,
        *,
        role: str,
        session_id: UUID | None,
    ) -> None:
        """Persist one successful or cached call with no content fields."""
        price = self._prices.get((response.provider, response.model))
        estimated_cost = None
        if response.cached:
            estimated_cost = Decimal("0")
        elif price is not None:
            estimated_cost = price.estimate(
                response.input_tokens, response.output_tokens
            )
        self._store(
            LLMCall(
                session_id=session_id,
                role=role,
                provider=response.provider,
                model=response.model,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                latency_ms=response.latency_ms,
                cached=response.cached,
                est_cost_usd=estimated_cost,
            )
        )

    def record_failure(
        self,
        *,
        provider: str,
        model: str,
        role: str,
        session_id: UUID | None,
        latency_ms: int,
        error_code: str,
    ) -> None:
        """Persist a sanitized failure code without provider response content."""
        self._store(
            LLMCall(
                session_id=session_id,
                role=role,
                provider=provider,
                model=model,
                input_tokens=0,
                output_tokens=0,
                latency_ms=max(0, latency_ms),
                cached=False,
                error_code=error_code[:100],
            )
        )

    def _store(self, record: LLMCall) -> None:
        with self._sessions() as session, session.begin():
            session.add(record)

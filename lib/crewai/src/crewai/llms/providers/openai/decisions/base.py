"""Shared building blocks for the Decisions models."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictStr,
)


class DecisionResponseError(ValueError):
    """The Decisions payload was not a usable decision."""


class DecisionModel(BaseModel):
    """Base for every Decisions model: frozen, and tolerant of extra API fields."""

    model_config = ConfigDict(frozen=True, populate_by_name=True, extra="ignore")


def require_number(value: Any) -> Any:
    """Accept only real JSON numbers.

    Pydantic would otherwise read ``True`` as 1.0 and ``"0.5"`` as 0.5, and
    the API sends neither for a probability.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("must be a number")
    return value


def require_text(value: str) -> str:
    """Reject empty and whitespace-only strings."""
    if not value.strip():
        raise ValueError("must not be blank")
    return value


Probability = Annotated[
    float,
    BeforeValidator(require_number),
    Field(ge=0.0, le=1.0, allow_inf_nan=False),
]
FiniteNumber = Annotated[
    float, BeforeValidator(require_number), Field(allow_inf_nan=False)
]
# ``"true"`` and ``True`` are different choices to the API, so a string must
# stay a string and a boolean must stay a boolean.
ChoiceValue = StrictStr | StrictBool

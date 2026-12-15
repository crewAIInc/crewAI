"""Configuration models for Swarm Guard execution governance and attestation."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class PolicyDecision(str, Enum):
    """Deterministic pre-flight policy decision."""

    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"


class ToolPolicyRule(BaseModel):
    """Authorization rule for a specific tool or wildcard pattern."""

    tool_name: str = Field(description="Exact tool name or '*' wildcard.")
    decision: PolicyDecision = Field(default=PolicyDecision.ALLOW)
    allowed_agents: set[str] | None = Field(
        default=None, description="If set, only these agent IDs/roles may invoke the tool."
    )
    denied_agents: set[str] | None = Field(
        default=None, description="Agent IDs/roles explicitly denied from invoking the tool."
    )
    require_approval: bool = Field(
        default=False, description="If True, escalates ALLOW decisions to REQUIRE_APPROVAL."
    )
    max_invocations: int | None = Field(
        default=None, ge=0, description="Optional per-tool invocation cap."
    )
    reason: str | None = Field(
        default=None, description="Human-readable explanation for this rule."
    )


class ModelPricing(BaseModel):
    """Per-1K-token pricing for a model using Decimal for exact arithmetic."""

    prompt_cost_per_1k: Decimal = Field(ge=Decimal("0"))
    completion_cost_per_1k: Decimal = Field(ge=Decimal("0"))
    cached_prompt_cost_per_1k: Decimal | None = Field(default=None, ge=Decimal("0"))

    @field_validator(
        "prompt_cost_per_1k",
        "completion_cost_per_1k",
        "cached_prompt_cost_per_1k",
        mode="before",
    )
    @classmethod
    def _coerce_decimal(cls, v: Any) -> Decimal | None:
        if v is None:
            return None
        return Decimal(str(v))


class SwarmGuardConfig(BaseModel):
    """Opt-in configuration for CrewAI Swarm Guard.

    Disabled by default (`enabled=False`) to preserve 100% backwards compatibility.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    enabled: bool = Field(
        default=False,
        description="Whether Swarm Guard execution governance is enabled.",
    )
    max_iterations: int | None = Field(
        default=None, ge=1, description="Maximum total execution iterations."
    )
    max_tool_invocations: int | None = Field(
        default=None, ge=0, description="Maximum total tool invocations."
    )
    max_retries: int | None = Field(
        default=None, ge=0, description="Maximum total retry attempts."
    )
    max_execution_seconds: float | None = Field(
        default=None, gt=0.0, description="Maximum wall-clock execution duration in seconds."
    )
    max_cumulative_spend: Decimal | None = Field(
        default=None, ge=Decimal("0"), description="Maximum cumulative spend across the crew."
    )
    max_task_spend: Decimal | None = Field(
        default=None, ge=Decimal("0"), description="Maximum spend per task."
    )
    max_agent_spend: Decimal | None = Field(
        default=None, ge=Decimal("0"), description="Maximum spend per agent."
    )
    model_pricing: dict[str, ModelPricing] = Field(
        default_factory=dict,
        description="Mapping of model name to ModelPricing.",
    )
    require_known_pricing: bool = Field(
        default=False,
        description="If True, fail when usage is recorded for a model without pricing.",
    )
    tool_policies: list[ToolPolicyRule] = Field(
        default_factory=list,
        description="Ordered list of tool authorization rules.",
    )
    default_tool_decision: PolicyDecision = Field(
        default=PolicyDecision.ALLOW,
        description="Fallback decision when no tool_policies rule matches.",
    )
    high_risk_tools: set[str] = Field(
        default_factory=set,
        description="Tools that require approval unless explicitly denied.",
    )
    restrict_repeated_identical_calls: bool = Field(
        default=False,
        description="Whether to restrict repeated identical tool+argument invocations.",
    )
    max_identical_calls: int = Field(
        default=3,
        ge=1,
        description="Maximum identical tool+argument calls before denial.",
    )
    attestation_enabled: bool = Field(
        default=False,
        description="Whether Ed25519 cryptographic attestation is enabled.",
    )
    block_on_attestation_failure: bool = Field(
        default=True,
        description="Whether attestation/signing failures block execution.",
    )
    retain_receipts: bool = Field(
        default=True,
        description="Whether execution receipts are retained in memory.",
    )
    signing_key_bytes: bytes | None = Field(
        default=None,
        exclude=True,
        repr=False,
        description="Raw 32-byte Ed25519 private key seed (never serialized or logged).",
    )
    public_key_bytes: bytes | None = Field(
        default=None,
        description="Raw 32-byte Ed25519 public key for verification.",
    )
    key_id: str | None = Field(
        default=None,
        description="Identifier for the active signing key.",
    )
    approval_callback: Callable[[Any], bool] | None = Field(
        default=None,
        exclude=True,
        repr=False,
        description="Optional callback invoked when a tool requires approval; returns True to approve.",
    )

    @field_validator(
        "max_cumulative_spend",
        "max_task_spend",
        "max_agent_spend",
        mode="before",
    )
    @classmethod
    def _coerce_spend_decimal(cls, v: Any) -> Decimal | None:
        if v is None:
            return None
        return Decimal(str(v))

    @model_validator(mode="after")
    def _validate_attestation_keys(self) -> SwarmGuardConfig:
        if self.signing_key_bytes is not None and len(self.signing_key_bytes) != 32:
            raise ValueError("signing_key_bytes must be exactly 32 bytes for Ed25519")
        if self.public_key_bytes is not None and len(self.public_key_bytes) != 32:
            raise ValueError("public_key_bytes must be exactly 32 bytes for Ed25519")
        return self

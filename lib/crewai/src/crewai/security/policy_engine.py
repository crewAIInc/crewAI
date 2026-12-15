"""Deterministic pre-flight policy engine for Swarm Guard."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field

from crewai.security.merkle import canonical_json, sha256_hex
from crewai.security.swarm_guard_config import (
    PolicyDecision,
    SwarmGuardConfig,
    ToolPolicyRule,
)


class PolicyEvaluationContext(BaseModel):
    """Immutable-by-convention input context for pre-flight policy evaluation."""

    agent_id: str | None = None
    task_id: str | None = None
    crew_id: str | None = None
    tool_name: str
    tool_arguments: dict[str, Any] = Field(default_factory=dict)
    iteration: int = 0
    invocation_count: int = 0
    tool_invocation_count: int = 0
    identical_call_count: int = 0
    retry_count: int = 0
    cumulative_spend: Decimal = Decimal("0")
    task_spend: Decimal = Decimal("0")
    agent_spend: Decimal = Decimal("0")
    elapsed_seconds: float = 0.0


class PolicyEvaluationResult(BaseModel):
    """Deterministic result of a pre-flight policy evaluation."""

    decision: PolicyDecision
    reason: str
    rule_matched: str | None = None
    arguments_hash: str


class PolicyEngine:
    """Deterministic pre-execution policy evaluator.

    Evaluates tool invocations against configured limits, authorization rules,
    and duplicate-call restrictions without mutating the original arguments.
    """

    def __init__(self, config: SwarmGuardConfig) -> None:
        self._config = config
        # Pre-index exact tool rules for O(1) lookup while preserving rule order.
        self._exact_rules: dict[str, list[ToolPolicyRule]] = {}
        self._wildcard_rules: list[ToolPolicyRule] = []
        for rule in config.tool_policies:
            if rule.tool_name == "*":
                self._wildcard_rules.append(rule)
            else:
                self._exact_rules.setdefault(rule.tool_name, []).append(rule)

    @staticmethod
    def hash_arguments(tool_arguments: Any) -> str:
        """Compute a canonical SHA-256 hash of tool arguments without mutating them."""
        try:
            return sha256_hex(canonical_json(tool_arguments))
        except Exception:
            return sha256_hex(repr(tool_arguments).encode("utf-8", errors="replace"))

    def evaluate(self, context: PolicyEvaluationContext) -> PolicyEvaluationResult:
        """Evaluate a tool invocation deterministically before execution."""
        if not context.tool_name or not isinstance(context.tool_name, str):
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                reason="Invalid or missing tool_name in policy context.",
                arguments_hash=self.hash_arguments(context.tool_arguments),
            )

        args_hash = self.hash_arguments(context.tool_arguments)
        cfg = self._config

        # 1. Execution timeout
        if (
            cfg.max_execution_seconds is not None
            and context.elapsed_seconds > cfg.max_execution_seconds
        ):
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                reason=(
                    f"Execution timeout exceeded ({context.elapsed_seconds:.2f}s > "
                    f"{cfg.max_execution_seconds:.2f}s)."
                ),
                rule_matched="max_execution_seconds",
                arguments_hash=args_hash,
            )

        # 2. Iteration limit
        if cfg.max_iterations is not None and context.iteration >= cfg.max_iterations:
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                reason=(
                    f"Maximum iterations reached ({context.iteration} >= "
                    f"{cfg.max_iterations})."
                ),
                rule_matched="max_iterations",
                arguments_hash=args_hash,
            )

        # 3. Total tool invocation limit
        if (
            cfg.max_tool_invocations is not None
            and context.invocation_count >= cfg.max_tool_invocations
        ):
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                reason=(
                    f"Maximum tool invocations reached ({context.invocation_count} >= "
                    f"{cfg.max_tool_invocations})."
                ),
                rule_matched="max_tool_invocations",
                arguments_hash=args_hash,
            )

        # 4. Retry limit
        if cfg.max_retries is not None and context.retry_count > cfg.max_retries:
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                reason=(
                    f"Maximum retries exceeded ({context.retry_count} > "
                    f"{cfg.max_retries})."
                ),
                rule_matched="max_retries",
                arguments_hash=args_hash,
            )

        # 5. Spend ceilings
        if (
            cfg.max_cumulative_spend is not None
            and context.cumulative_spend >= cfg.max_cumulative_spend
        ):
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                reason=(
                    f"Cumulative spend ceiling reached ({context.cumulative_spend} >= "
                    f"{cfg.max_cumulative_spend})."
                ),
                rule_matched="max_cumulative_spend",
                arguments_hash=args_hash,
            )

        if (
            cfg.max_task_spend is not None
            and context.task_spend >= cfg.max_task_spend
        ):
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                reason=(
                    f"Task spend ceiling reached ({context.task_spend} >= "
                    f"{cfg.max_task_spend})."
                ),
                rule_matched="max_task_spend",
                arguments_hash=args_hash,
            )

        if (
            cfg.max_agent_spend is not None
            and context.agent_spend >= cfg.max_agent_spend
        ):
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                reason=(
                    f"Agent spend ceiling reached ({context.agent_spend} >= "
                    f"{cfg.max_agent_spend})."
                ),
                rule_matched="max_agent_spend",
                arguments_hash=args_hash,
            )

        # 6. Repeated identical call restriction
        if (
            cfg.restrict_repeated_identical_calls
            and context.identical_call_count >= cfg.max_identical_calls
        ):
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                reason=(
                    f"Repeated identical call limit reached for tool '{context.tool_name}' "
                    f"({context.identical_call_count} >= {cfg.max_identical_calls})."
                ),
                rule_matched="restrict_repeated_identical_calls",
                arguments_hash=args_hash,
            )

        # 7. Tool authorization rules (exact match first, then wildcard)
        candidate_rules = (
            self._exact_rules.get(context.tool_name, []) + self._wildcard_rules
        )
        for rule in candidate_rules:
            result = self._evaluate_rule(rule, context, args_hash)
            if result is not None:
                return result

        # 8. High-risk tool check
        if context.tool_name in cfg.high_risk_tools:
            return PolicyEvaluationResult(
                decision=PolicyDecision.REQUIRE_APPROVAL,
                reason=f"Tool '{context.tool_name}' is marked high-risk and requires approval.",
                rule_matched="high_risk_tools",
                arguments_hash=args_hash,
            )

        # 9. Default decision
        return PolicyEvaluationResult(
            decision=cfg.default_tool_decision,
            reason=f"Default policy decision '{cfg.default_tool_decision.value}' applied.",
            rule_matched="default_tool_decision",
            arguments_hash=args_hash,
        )

    @staticmethod
    def _evaluate_rule(
        rule: ToolPolicyRule,
        context: PolicyEvaluationContext,
        args_hash: str,
    ) -> PolicyEvaluationResult | None:
        agent_id = context.agent_id

        if rule.denied_agents is not None and agent_id in rule.denied_agents:
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                reason=rule.reason
                or f"Agent '{agent_id}' is explicitly denied from using '{context.tool_name}'.",
                rule_matched=f"rule:{rule.tool_name}:denied_agents",
                arguments_hash=args_hash,
            )

        if rule.allowed_agents is not None and agent_id not in rule.allowed_agents:
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                reason=rule.reason
                or f"Agent '{agent_id}' is not in allowed_agents for '{context.tool_name}'.",
                rule_matched=f"rule:{rule.tool_name}:allowed_agents",
                arguments_hash=args_hash,
            )

        if (
            rule.max_invocations is not None
            and context.tool_invocation_count >= rule.max_invocations
        ):
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                reason=rule.reason
                or f"Per-tool invocation limit reached for '{context.tool_name}' ({context.tool_invocation_count} >= {rule.max_invocations}).",
                rule_matched=f"rule:{rule.tool_name}:max_invocations",
                arguments_hash=args_hash,
            )

        decision = rule.decision
        if decision == PolicyDecision.ALLOW and rule.require_approval:
            decision = PolicyDecision.REQUIRE_APPROVAL

        return PolicyEvaluationResult(
            decision=decision,
            reason=rule.reason
            or f"Matched policy rule for '{rule.tool_name}': {decision.value}.",
            rule_matched=f"rule:{rule.tool_name}",
            arguments_hash=args_hash,
        )

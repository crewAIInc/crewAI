"""Centralized execution governor for Swarm Guard."""

from __future__ import annotations

import threading
import time
from typing import Any

from crewai.security.exceptions import (
    ApprovalRequiredError,
    BudgetExhaustedError,
    ExecutionTimeoutError,
    IterationLimitError,
    PolicyDeniedError,
    RetryLimitError,
)
from crewai.security.policy_engine import (
    PolicyEngine,
    PolicyEvaluationContext,
    PolicyEvaluationResult,
)
from crewai.security.spend_containment import SpendContainment
from crewai.security.swarm_guard_config import PolicyDecision, SwarmGuardConfig


class ExecutionGovernor:
    """Thread-safe per-execution governor enforcing limits, policy, and spend."""

    def __init__(self, config: SwarmGuardConfig) -> None:
        self._config = config
        self._policy_engine = PolicyEngine(config)
        self._spend = SpendContainment(config)
        self._lock = threading.RLock()
        self._start_time = time.monotonic()
        self._invocation_count = 0
        self._iteration_count = 0
        self._retry_count = 0
        self._tool_invocations: dict[str, int] = {}
        self._identical_calls: dict[tuple[str, str], int] = {}

    @property
    def spend(self) -> SpendContainment:
        return self._spend

    @property
    def invocation_count(self) -> int:
        with self._lock:
            return self._invocation_count

    @property
    def iteration_count(self) -> int:
        with self._lock:
            return self._iteration_count

    @property
    def retry_count(self) -> int:
        with self._lock:
            return self._retry_count

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self._start_time

    def reset(self) -> None:
        """Reset all execution counters, timers, and spend state."""
        with self._lock:
            self._start_time = time.monotonic()
            self._invocation_count = 0
            self._iteration_count = 0
            self._retry_count = 0
            self._tool_invocations.clear()
            self._identical_calls.clear()
            self._spend.reset()

    def record_iteration(self) -> int:
        """Increment and validate iteration count."""
        with self._lock:
            if (
                self._config.max_iterations is not None
                and self._iteration_count >= self._config.max_iterations
            ):
                raise IterationLimitError(
                    f"Maximum iterations reached ({self._iteration_count} >= "
                    f"{self._config.max_iterations})."
                )
            self._iteration_count += 1
            return self._iteration_count

    def record_retry(self) -> int:
        """Increment and validate retry count."""
        with self._lock:
            if (
                self._config.max_retries is not None
                and self._retry_count >= self._config.max_retries
            ):
                raise RetryLimitError(
                    f"Maximum retries reached ({self._retry_count} >= "
                    f"{self._config.max_retries})."
                )
            self._retry_count += 1
            return self._retry_count

    def pre_flight_check(
        self,
        *,
        tool_name: str,
        tool_arguments: dict[str, Any] | None = None,
        agent_id: str | None = None,
        task_id: str | None = None,
        crew_id: str | None = None,
    ) -> PolicyEvaluationResult:
        """Atomically evaluate policy and reserve an invocation slot.

        Raises:
            PolicyDeniedError, ApprovalRequiredError, BudgetExhaustedError,
            IterationLimitError, RetryLimitError, ExecutionTimeoutError
        """
        args = tool_arguments if tool_arguments is not None else {}
        args_hash = PolicyEngine.hash_arguments(args)

        with self._lock:
            ctx = PolicyEvaluationContext(
                agent_id=agent_id,
                task_id=task_id,
                crew_id=crew_id,
                tool_name=tool_name,
                tool_arguments=args,
                iteration=self._iteration_count,
                invocation_count=self._invocation_count,
                tool_invocation_count=self._tool_invocations.get(tool_name, 0),
                identical_call_count=self._identical_calls.get((tool_name, args_hash), 0),
                retry_count=self._retry_count,
                cumulative_spend=self._spend.cumulative_spend,
                task_spend=self._spend.get_task_spend(task_id),
                agent_spend=self._spend.get_agent_spend(agent_id),
                elapsed_seconds=self.elapsed_seconds(),
            )
            result = self._policy_engine.evaluate(ctx)

            if result.decision == PolicyDecision.REQUIRE_APPROVAL:
                approved = False
                if self._config.approval_callback is not None:
                    approved = bool(self._config.approval_callback(ctx))
                if not approved:
                    raise ApprovalRequiredError(
                        result.reason, tool_name=tool_name, reason=result.reason
                    )
                result = PolicyEvaluationResult(
                    decision=PolicyDecision.ALLOW,
                    reason=f"Approved via callback: {result.reason}",
                    rule_matched=result.rule_matched,
                    arguments_hash=result.arguments_hash,
                )

            if result.decision == PolicyDecision.DENY:
                if result.rule_matched == "max_execution_seconds":
                    raise ExecutionTimeoutError(result.reason)
                if result.rule_matched == "max_iterations":
                    raise IterationLimitError(result.reason)
                if result.rule_matched == "max_retries":
                    raise RetryLimitError(result.reason)
                if result.rule_matched in {
                    "max_cumulative_spend",
                    "max_task_spend",
                    "max_agent_spend",
                }:
                    raise BudgetExhaustedError(result.reason)
                raise PolicyDeniedError(
                    result.reason, tool_name=tool_name, reason=result.reason
                )

            # Allowed: atomically increment counters
            self._invocation_count += 1
            self._tool_invocations[tool_name] = (
                self._tool_invocations.get(tool_name, 0) + 1
            )
            self._identical_calls[(tool_name, args_hash)] = (
                self._identical_calls.get((tool_name, args_hash), 0) + 1
            )
            return result

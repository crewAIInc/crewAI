"""Deterministic spend containment and token-cost accounting."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import threading
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from crewai.security.exceptions import BudgetExhaustedError, MissingUsageError
from crewai.security.swarm_guard_config import ModelPricing, SwarmGuardConfig


class SpendRecord(BaseModel):
    """Immutable record of a single accounted usage event."""

    record_id: str
    model: str
    agent_id: str | None = None
    task_id: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    cost: Decimal = Decimal("0")
    is_estimated: bool = True
    pricing_known: bool = True
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class _BudgetReservation(BaseModel):
    reservation_id: str
    amount: Decimal
    agent_id: str | None = None
    task_id: str | None = None


class SpendContainment:
    """Thread-safe, Decimal-exact spend tracker and budget enforcer."""

    def __init__(self, config: SwarmGuardConfig) -> None:
        self._config = config
        self._lock = threading.RLock()
        self._cumulative_spend = Decimal("0")
        self._task_spend: dict[str, Decimal] = {}
        self._agent_spend: dict[str, Decimal] = {}
        self._reserved_total = Decimal("0")
        self._reserved_by_task: dict[str, Decimal] = {}
        self._reserved_by_agent: dict[str, Decimal] = {}
        self._reservations: dict[str, _BudgetReservation] = {}
        self._seen_record_ids: set[str] = set()
        self._records: list[SpendRecord] = []
        self._last_cumulative_by_source: dict[str, tuple[int, int, int]] = {}

    @property
    def cumulative_spend(self) -> Decimal:
        with self._lock:
            return self._cumulative_spend

    def get_task_spend(self, task_id: str | None) -> Decimal:
        if not task_id:
            return Decimal("0")
        with self._lock:
            return self._task_spend.get(task_id, Decimal("0"))

    def get_agent_spend(self, agent_id: str | None) -> Decimal:
        if not agent_id:
            return Decimal("0")
        with self._lock:
            return self._agent_spend.get(agent_id, Decimal("0"))

    @property
    def records(self) -> list[SpendRecord]:
        with self._lock:
            return list(self._records)

    def reset(self) -> None:
        """Reset all spend counters, reservations, and deduplication state."""
        with self._lock:
            self._cumulative_spend = Decimal("0")
            self._task_spend.clear()
            self._agent_spend.clear()
            self._reserved_total = Decimal("0")
            self._reserved_by_task.clear()
            self._reserved_by_agent.clear()
            self._reservations.clear()
            self._seen_record_ids.clear()
            self._records.clear()
            self._last_cumulative_by_source.clear()

    def _check_ceilings(
        self,
        additional: Decimal,
        *,
        agent_id: str | None = None,
        task_id: str | None = None,
    ) -> None:
        cfg = self._config
        if (
            cfg.max_cumulative_spend is not None
            and self._cumulative_spend + self._reserved_total + additional
            > cfg.max_cumulative_spend
        ):
            raise BudgetExhaustedError(
                f"Cumulative spend limit exceeded: "
                f"{self._cumulative_spend + self._reserved_total + additional} > "
                f"{cfg.max_cumulative_spend}"
            )
        if cfg.max_task_spend is not None and task_id:
            current_task = self._task_spend.get(task_id, Decimal("0")) + self._reserved_by_task.get(
                task_id, Decimal("0")
            )
            if current_task + additional > cfg.max_task_spend:
                raise BudgetExhaustedError(
                    f"Task '{task_id}' spend limit exceeded: "
                    f"{current_task + additional} > {cfg.max_task_spend}"
                )
        if cfg.max_agent_spend is not None and agent_id:
            current_agent = self._agent_spend.get(agent_id, Decimal("0")) + self._reserved_by_agent.get(
                agent_id, Decimal("0")
            )
            if current_agent + additional > cfg.max_agent_spend:
                raise BudgetExhaustedError(
                    f"Agent '{agent_id}' spend limit exceeded: "
                    f"{current_agent + additional} > {cfg.max_agent_spend}"
                )

    def reserve_budget(
        self,
        amount: Decimal,
        *,
        agent_id: str | None = None,
        task_id: str | None = None,
    ) -> str:
        """Atomically reserve ``amount`` against configured ceilings."""
        if amount < Decimal("0"):
            raise ValueError("Reservation amount must be non-negative.")
        with self._lock:
            self._check_ceilings(amount, agent_id=agent_id, task_id=task_id)
            res_id = str(uuid4())
            self._reservations[res_id] = _BudgetReservation(
                reservation_id=res_id,
                amount=amount,
                agent_id=agent_id,
                task_id=task_id,
            )
            self._reserved_total += amount
            if task_id:
                self._reserved_by_task[task_id] = (
                    self._reserved_by_task.get(task_id, Decimal("0")) + amount
                )
            if agent_id:
                self._reserved_by_agent[agent_id] = (
                    self._reserved_by_agent.get(agent_id, Decimal("0")) + amount
                )
            return res_id

    def release_reservation(self, reservation_id: str) -> None:
        """Release a previously held budget reservation (e.g., on tool failure)."""
        with self._lock:
            res = self._reservations.pop(reservation_id, None)
            if res is None:
                return
            self._reserved_total = max(Decimal("0"), self._reserved_total - res.amount)
            if res.task_id and res.task_id in self._reserved_by_task:
                self._reserved_by_task[res.task_id] = max(
                    Decimal("0"), self._reserved_by_task[res.task_id] - res.amount
                )
            if res.agent_id and res.agent_id in self._reserved_by_agent:
                self._reserved_by_agent[res.agent_id] = max(
                    Decimal("0"), self._reserved_by_agent[res.agent_id] - res.amount
                )

    def calculate_cost(
        self,
        *,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_prompt_tokens: int = 0,
    ) -> tuple[Decimal, bool]:
        """Calculate (cost, pricing_known) using Decimal arithmetic."""
        pricing: ModelPricing | None = self._config.model_pricing.get(model)
        if pricing is None:
            if self._config.require_known_pricing:
                raise MissingUsageError(
                    f"No pricing configured for model '{model}' and require_known_pricing=True."
                )
            return Decimal("0"), False

        non_cached_prompt = max(0, prompt_tokens - cached_prompt_tokens)
        thousand = Decimal("1000")
        prompt_cost = (Decimal(non_cached_prompt) / thousand) * pricing.prompt_cost_per_1k
        cached_rate = (
            pricing.cached_prompt_cost_per_1k
            if pricing.cached_prompt_cost_per_1k is not None
            else pricing.prompt_cost_per_1k
        )
        cached_cost = (Decimal(cached_prompt_tokens) / thousand) * cached_rate
        completion_cost = (Decimal(completion_tokens) / thousand) * pricing.completion_cost_per_1k
        return prompt_cost + cached_cost + completion_cost, True

    def record_usage(
        self,
        *,
        record_id: str,
        model: str,
        usage: Any,
        agent_id: str | None = None,
        task_id: str | None = None,
        is_estimated: bool = True,
    ) -> SpendRecord | None:
        """Record token usage and enforce spend ceilings.

        Deduplicates by ``record_id`` so the same usage event is never charged twice.
        Never invents token usage when ``usage`` is None.
        """
        if usage is None:
            if self._config.require_known_pricing:
                raise MissingUsageError(
                    f"Usage metrics unavailable for model '{model}' (record_id={record_id})."
                )
            return None

        if isinstance(usage, dict):
            prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
            completion_tokens = int(usage.get("completion_tokens", 0) or 0)
            cached_prompt_tokens = int(usage.get("cached_prompt_tokens", 0) or 0)
        else:
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            cached_prompt_tokens = int(getattr(usage, "cached_prompt_tokens", 0) or 0)

        with self._lock:
            if record_id in self._seen_record_ids:
                return None

            cost, pricing_known = self.calculate_cost(
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_prompt_tokens=cached_prompt_tokens,
            )

            self._seen_record_ids.add(record_id)
            self._cumulative_spend += cost
            if task_id:
                self._task_spend[task_id] = self._task_spend.get(task_id, Decimal("0")) + cost
            if agent_id:
                self._agent_spend[agent_id] = self._agent_spend.get(agent_id, Decimal("0")) + cost

            record = SpendRecord(
                record_id=record_id,
                model=model,
                agent_id=agent_id,
                task_id=task_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_prompt_tokens=cached_prompt_tokens,
                cost=cost,
                is_estimated=is_estimated,
                pricing_known=pricing_known,
            )
            self._records.append(record)

            # Enforce ceilings after recording so the overage is visible in records.
            self._check_ceilings(Decimal("0"), agent_id=agent_id, task_id=task_id)
            return record

    def record_cumulative_usage(
        self,
        *,
        source_id: str,
        model: str,
        usage: Any,
        agent_id: str | None = None,
        task_id: str | None = None,
        is_estimated: bool = True,
    ) -> SpendRecord | None:
        """Record a cumulative usage snapshot by charging only the delta since the last snapshot for ``source_id``."""
        if usage is None:
            if self._config.require_known_pricing:
                raise MissingUsageError(
                    f"Usage metrics unavailable for model '{model}' (source_id={source_id})."
                )
            return None

        if isinstance(usage, dict):
            prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
            completion_tokens = int(usage.get("completion_tokens", 0) or 0)
            cached_prompt_tokens = int(usage.get("cached_prompt_tokens", 0) or 0)
        else:
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            cached_prompt_tokens = int(getattr(usage, "cached_prompt_tokens", 0) or 0)

        with self._lock:
            prev_p, prev_c, prev_cached = self._last_cumulative_by_source.get(
                source_id, (0, 0, 0)
            )
            delta_p = max(0, prompt_tokens - prev_p)
            delta_c = max(0, completion_tokens - prev_c)
            delta_cached = max(0, cached_prompt_tokens - prev_cached)

            if delta_p == 0 and delta_c == 0 and delta_cached == 0:
                return None

            self._last_cumulative_by_source[source_id] = (
                max(prev_p, prompt_tokens),
                max(prev_c, completion_tokens),
                max(prev_cached, cached_prompt_tokens),
            )
            rec_id = f"cum:{source_id}:{prompt_tokens}:{completion_tokens}:{cached_prompt_tokens}"
            return self.record_usage(
                record_id=rec_id,
                model=model,
                usage={
                    "prompt_tokens": delta_p,
                    "completion_tokens": delta_c,
                    "cached_prompt_tokens": delta_cached,
                },
                agent_id=agent_id,
                task_id=task_id,
                is_estimated=is_estimated,
            )

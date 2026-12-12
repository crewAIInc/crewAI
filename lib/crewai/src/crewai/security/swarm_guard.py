"""SwarmGuard: Unified execution governance, spend containment, and attestation."""

from __future__ import annotations

import threading
from typing import Any

from crewai.security.attestation import (
    AttestationEngine,
    ExecutionReceipt,
    HandoffReceipt,
    ReceiptType,
)
from crewai.security.exceptions import AttestationError
from crewai.security.execution_governor import ExecutionGovernor
from crewai.security.merkle import MerkleProof, MerkleTrail
from crewai.security.policy_engine import PolicyEvaluationResult
from crewai.security.spend_containment import SpendRecord
from crewai.security.swarm_guard_config import SwarmGuardConfig


class SwarmGuard:
    """Per-execution Swarm Guard session coordinating governance and attestation."""

    def __init__(self, config: SwarmGuardConfig) -> None:
        self._config = config
        self._governor = ExecutionGovernor(config)
        self._attestation = AttestationEngine(
            signing_key_bytes=config.signing_key_bytes,
            public_key_bytes=config.public_key_bytes,
            key_id=config.key_id,
        )
        self._merkle = MerkleTrail()
        self._receipts: list[ExecutionReceipt] = []
        self._last_receipt_hash: str | None = None
        self._lock = threading.RLock()

    @property
    def config(self) -> SwarmGuardConfig:
        return self._config

    @property
    def governor(self) -> ExecutionGovernor:
        return self._governor

    @property
    def attestation(self) -> AttestationEngine:
        return self._attestation

    @property
    def merkle(self) -> MerkleTrail:
        return self._merkle

    @property
    def receipts(self) -> list[ExecutionReceipt]:
        with self._lock:
            return list(self._receipts)

    def _record_receipt(self, receipt: ExecutionReceipt) -> ExecutionReceipt:
        with self._lock:
            receipt.previous_receipt_hash = self._last_receipt_hash
            if self._config.attestation_enabled:
                try:
                    self._attestation.sign_receipt(receipt)
                except AttestationError:
                    if self._config.block_on_attestation_failure:
                        raise
            payload = receipt.signable_payload()
            self._merkle.append(payload)
            self._last_receipt_hash = receipt.content_hash()
            if self._config.retain_receipts:
                self._receipts.append(receipt)
            return receipt

    def evaluate_tool_call(
        self,
        *,
        tool_name: str,
        tool_arguments: dict[str, Any] | None = None,
        agent_id: str | None = None,
        task_id: str | None = None,
        crew_id: str | None = None,
    ) -> PolicyEvaluationResult:
        """Run pre-flight policy & limit checks and emit an execution receipt."""
        try:
            result = self._governor.pre_flight_check(
                tool_name=tool_name,
                tool_arguments=tool_arguments,
                agent_id=agent_id,
                task_id=task_id,
                crew_id=crew_id,
            )
            if self._config.attestation_enabled or self._config.retain_receipts:
                self._record_receipt(
                    ExecutionReceipt(
                        receipt_type="tool_invocation",
                        agent_id=agent_id,
                        task_id=task_id,
                        crew_id=crew_id,
                        tool_name=tool_name,
                        decision=result.decision.value,
                        arguments_hash=result.arguments_hash,
                    )
                )
            return result
        except Exception as exc:
            if self._config.attestation_enabled or self._config.retain_receipts:
                self._record_receipt(
                    ExecutionReceipt(
                        receipt_type="tool_invocation",
                        agent_id=agent_id,
                        task_id=task_id,
                        crew_id=crew_id,
                        tool_name=tool_name,
                        decision=f"blocked:{type(exc).__name__}",
                    )
                )
            raise

    def record_task_event(
        self,
        *,
        receipt_type: ReceiptType,
        agent_id: str | None = None,
        task_id: str | None = None,
        crew_id: str | None = None,
        decision: str = "completed",
    ) -> ExecutionReceipt:
        """Record a task or crew lifecycle receipt."""
        return self._record_receipt(
            ExecutionReceipt(
                receipt_type=receipt_type,
                agent_id=agent_id,
                task_id=task_id,
                crew_id=crew_id,
                decision=decision,
            )
        )

    def record_handoff(
        self,
        *,
        sending_agent_id: str,
        receiving_agent_id: str,
        parent_task_id: str | None = None,
        child_task_id: str | None = None,
        crew_id: str | None = None,
        parent_receipt_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        decision: str = "handoff",
    ) -> HandoffReceipt:
        """Record and optionally sign an agent-to-agent handoff receipt."""
        with self._lock:
            receipt = self._attestation.create_handoff_receipt(
                sending_agent_id=sending_agent_id,
                receiving_agent_id=receiving_agent_id,
                parent_task_id=parent_task_id,
                child_task_id=child_task_id,
                crew_id=crew_id,
                parent_receipt_id=parent_receipt_id,
                previous_receipt_hash=self._last_receipt_hash,
                metadata=metadata,
                sign=False,
            )
            receipt.decision = decision
            return self._record_receipt(receipt)  # type: ignore[return-value]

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
        """Record LLM token usage and enforce spend ceilings."""
        return self._governor.spend.record_usage(
            record_id=record_id,
            model=model,
            usage=usage,
            agent_id=agent_id,
            task_id=task_id,
            is_estimated=is_estimated,
        )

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
        """Record a cumulative usage snapshot, charging only the delta since the last snapshot."""
        return self._governor.spend.record_cumulative_usage(
            source_id=source_id,
            model=model,
            usage=usage,
            agent_id=agent_id,
            task_id=task_id,
            is_estimated=is_estimated,
        )

    def get_merkle_proof(self, index: int) -> MerkleProof:
        """Return a Merkle inclusion proof for receipt at ``index``."""
        with self._lock:
            return self._merkle.get_proof(index)

    def verify_trail(self) -> bool:
        """Verify receipt chain hashes and, if attestation is enabled, Ed25519 signatures."""
        with self._lock:
            prev_hash: str | None = None
            for idx, receipt in enumerate(self._receipts):
                if receipt.previous_receipt_hash != prev_hash:
                    return False
                if self._config.attestation_enabled:
                    if not self._attestation.verify_receipt(receipt):
                        return False
                proof = self._merkle.get_proof(idx)
                if not MerkleTrail.verify_proof(proof):
                    return False
                prev_hash = receipt.content_hash()
            return True

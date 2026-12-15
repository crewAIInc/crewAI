"""Comprehensive tests for Swarm Guard governance, spend containment, and attestation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import time

import pytest

from crewai.security.attestation import (
    AttestationEngine,
    ExecutionReceipt,
    HandoffReceipt,
)
from crewai.security.exceptions import (
    ApprovalRequiredError,
    BudgetExhaustedError,
    ExecutionTimeoutError,
    IterationLimitError,
    MissingSigningKeyError,
    MissingUsageError,
    PolicyDeniedError,
    RetryLimitError,
)
from crewai.security.execution_governor import ExecutionGovernor
from crewai.security.merkle import MerkleTrail, canonical_json
from crewai.security.policy_engine import PolicyEngine, PolicyEvaluationContext
from crewai.security.spend_containment import SpendContainment
from crewai.security.swarm_guard import SwarmGuard
from crewai.security.swarm_guard_config import (
    ModelPricing,
    PolicyDecision,
    SwarmGuardConfig,
    ToolPolicyRule,
)


# ---------------------------------------------------------------------------
# Policy Engine Tests
# ---------------------------------------------------------------------------


def test_policy_engine_allow_deny_and_require_approval() -> None:
    cfg = SwarmGuardConfig(
        enabled=True,
        tool_policies=[
            ToolPolicyRule(
                tool_name="delete_db",
                decision=PolicyDecision.DENY,
                reason="Destructive tool disabled",
            ),
            ToolPolicyRule(
                tool_name="deploy_prod",
                decision=PolicyDecision.ALLOW,
                require_approval=True,
            ),
            ToolPolicyRule(
                tool_name="search_web",
                allowed_agents={"researcher"},
                decision=PolicyDecision.ALLOW,
            ),
        ],
        high_risk_tools={"execute_shell"},
    )
    engine = PolicyEngine(cfg)

    # Allowed
    res_allow = engine.evaluate(
        PolicyEvaluationContext(agent_id="researcher", tool_name="search_web")
    )
    assert res_allow.decision == PolicyDecision.ALLOW

    # Unauthorized agent
    res_unauth = engine.evaluate(
        PolicyEvaluationContext(agent_id="intern", tool_name="search_web")
    )
    assert res_unauth.decision == PolicyDecision.DENY

    # Explicit deny
    res_deny = engine.evaluate(
        PolicyEvaluationContext(agent_id="researcher", tool_name="delete_db")
    )
    assert res_deny.decision == PolicyDecision.DENY

    # Escalated to require_approval
    res_req = engine.evaluate(
        PolicyEvaluationContext(agent_id="researcher", tool_name="deploy_prod")
    )
    assert res_req.decision == PolicyDecision.REQUIRE_APPROVAL

    # High-risk tool
    res_hr = engine.evaluate(
        PolicyEvaluationContext(agent_id="researcher", tool_name="execute_shell")
    )
    assert res_hr.decision == PolicyDecision.REQUIRE_APPROVAL


def test_policy_engine_does_not_mutate_arguments_and_is_deterministic() -> None:
    cfg = SwarmGuardConfig(enabled=True)
    engine = PolicyEngine(cfg)
    args = {"b": 2, "a": 1, "nested": {"y": 10, "x": 20}}
    args_copy = {"b": 2, "a": 1, "nested": {"y": 10, "x": 20}}

    r1 = engine.evaluate(PolicyEvaluationContext(tool_name="t1", tool_arguments=args))
    r2 = engine.evaluate(
        PolicyEvaluationContext(
            tool_name="t1",
            tool_arguments={"a": 1, "b": 2, "nested": {"x": 20, "y": 10}},
        )
    )
    assert args == args_copy
    assert r1.arguments_hash == r2.arguments_hash
    assert r1.decision == r2.decision


def test_policy_engine_invalid_tool_name_fails_safe() -> None:
    engine = PolicyEngine(SwarmGuardConfig(enabled=True))
    res = engine.evaluate(PolicyEvaluationContext(tool_name=""))
    assert res.decision == PolicyDecision.DENY


# ---------------------------------------------------------------------------
# Execution Governor Tests
# ---------------------------------------------------------------------------


def test_execution_governor_limits_and_reset() -> None:
    cfg = SwarmGuardConfig(
        enabled=True,
        max_tool_invocations=2,
        max_iterations=2,
        max_retries=1,
        restrict_repeated_identical_calls=True,
        max_identical_calls=2,
    )
    gov = ExecutionGovernor(cfg)

    gov.pre_flight_check(tool_name="search", tool_arguments={"q": "a"})
    gov.pre_flight_check(tool_name="search", tool_arguments={"q": "b"})
    with pytest.raises(PolicyDeniedError):
        gov.pre_flight_check(tool_name="search", tool_arguments={"q": "c"})

    gov.record_iteration()
    gov.record_iteration()
    with pytest.raises(IterationLimitError):
        gov.record_iteration()

    gov.record_retry()
    with pytest.raises(RetryLimitError):
        gov.record_retry()

    gov.reset()
    assert gov.invocation_count == 0
    assert gov.iteration_count == 0
    assert gov.retry_count == 0
    gov.pre_flight_check(tool_name="search", tool_arguments={"q": "a"})


def test_execution_governor_timeout() -> None:
    cfg = SwarmGuardConfig(enabled=True, max_execution_seconds=0.01)
    gov = ExecutionGovernor(cfg)
    time.sleep(0.02)
    with pytest.raises(ExecutionTimeoutError):
        gov.pre_flight_check(tool_name="search")


def test_execution_governor_approval_callback() -> None:
    cfg_deny = SwarmGuardConfig(enabled=True, high_risk_tools={"deploy"})
    gov_deny = ExecutionGovernor(cfg_deny)
    with pytest.raises(ApprovalRequiredError):
        gov_deny.pre_flight_check(tool_name="deploy")

    cfg_allow = SwarmGuardConfig(
        enabled=True,
        high_risk_tools={"deploy"},
        approval_callback=lambda ctx: ctx.tool_name == "deploy",
    )
    gov_allow = ExecutionGovernor(cfg_allow)
    res = gov_allow.pre_flight_check(tool_name="deploy")
    assert res.decision == PolicyDecision.ALLOW


def test_execution_governor_concurrent_invocations() -> None:
    cfg = SwarmGuardConfig(enabled=True, max_tool_invocations=5)
    gov = ExecutionGovernor(cfg)

    def _call(i: int) -> bool:
        try:
            gov.pre_flight_check(tool_name="t", tool_arguments={"i": i})
            return True
        except PolicyDeniedError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_call, range(20)))

    assert sum(results) == 5
    assert gov.invocation_count == 5


# ---------------------------------------------------------------------------
# Spend Containment Tests
# ---------------------------------------------------------------------------


def test_spend_containment_decimal_precision_and_deduplication() -> None:
    cfg = SwarmGuardConfig(
        enabled=True,
        max_cumulative_spend=Decimal("0.010"),
        model_pricing={
            "gpt-4o": ModelPricing(
                prompt_cost_per_1k=Decimal("0.005"),
                completion_cost_per_1k=Decimal("0.015"),
            )
        },
    )
    spend = SpendContainment(cfg)

    rec1 = spend.record_usage(
        record_id="req-1",
        model="gpt-4o",
        usage={"prompt_tokens": 500, "completion_tokens": 200},
        agent_id="a1",
        task_id="t1",
    )
    assert rec1 is not None
    assert rec1.cost == Decimal("0.0055")

    # Duplicate record_id must not double-count
    dup = spend.record_usage(
        record_id="req-1",
        model="gpt-4o",
        usage={"prompt_tokens": 500, "completion_tokens": 200},
        agent_id="a1",
        task_id="t1",
    )
    assert dup is None
    assert spend.cumulative_spend == Decimal("0.0055")

    # Exceeding ceiling raises BudgetExhaustedError
    with pytest.raises(BudgetExhaustedError):
        spend.record_usage(
            record_id="req-2",
            model="gpt-4o",
            usage={"prompt_tokens": 1000, "completion_tokens": 200},
            agent_id="a1",
            task_id="t1",
        )


def test_spend_containment_reservation_and_missing_usage() -> None:
    cfg = SwarmGuardConfig(
        enabled=True,
        max_cumulative_spend=Decimal("1.00"),
        require_known_pricing=True,
    )
    spend = SpendContainment(cfg)

    res_id = spend.reserve_budget(Decimal("0.80"), agent_id="a1", task_id="t1")
    with pytest.raises(BudgetExhaustedError):
        spend.reserve_budget(Decimal("0.30"), agent_id="a1", task_id="t1")
    spend.release_reservation(res_id)
    res_id2 = spend.reserve_budget(Decimal("0.30"), agent_id="a1", task_id="t1")
    spend.release_reservation(res_id2)

    with pytest.raises(MissingUsageError):
        spend.record_usage(record_id="r1", model="unknown-model", usage=None)


# ---------------------------------------------------------------------------
# Cryptographic Attestation & Merkle Trail Tests
# ---------------------------------------------------------------------------


def test_ed25519_attestation_sign_verify_and_key_rotation() -> None:
    priv1, pub1 = AttestationEngine.generate_keypair()
    priv2, pub2 = AttestationEngine.generate_keypair()

    engine = AttestationEngine(signing_key_bytes=priv1, key_id="k1")
    receipt = ExecutionReceipt(
        receipt_type="tool_invocation",
        agent_id="researcher",
        tool_name="search",
        decision="allow",
    )
    engine.sign_receipt(receipt)
    assert engine.verify_receipt(receipt, public_key_bytes=pub1)

    # Tampering fails verification
    receipt.decision = "deny"
    assert not engine.verify_receipt(receipt, public_key_bytes=pub1)

    # Key rotation retains old public key for historical verification
    engine.rotate_key("k2", priv2)
    receipt2 = ExecutionReceipt(
        receipt_type="tool_invocation",
        agent_id="analyst",
        tool_name="calc",
        decision="allow",
    )
    engine.sign_receipt(receipt2)
    assert engine.verify_receipt(receipt2, public_key_bytes=pub2)
    assert not engine.verify_receipt(receipt2, public_key_bytes=pub1)


def test_attestation_missing_key_raises() -> None:
    engine = AttestationEngine()
    receipt = ExecutionReceipt(receipt_type="tool_invocation", decision="allow")
    with pytest.raises(MissingSigningKeyError):
        engine.sign_receipt(receipt)


def test_merkle_trail_proofs_and_tamper_detection() -> None:
    trail = MerkleTrail()
    assert trail.root() is None

    # Single leaf
    h0 = trail.append(canonical_json({"step": 0}))
    assert trail.root() == h0
    p0 = trail.get_proof(0)
    assert MerkleTrail.verify_proof(p0)

    # Odd number of leaves (3)
    trail.append(canonical_json({"step": 1}))
    trail.append(canonical_json({"step": 2}))
    root3 = trail.root()
    assert root3 is not None

    for idx in range(3):
        proof = trail.get_proof(idx)
        assert proof.root == root3
        assert MerkleTrail.verify_proof(proof)

    # Tampered proof fails
    bad_proof = trail.get_proof(1)
    bad_proof.leaf_hash = "0" * 64
    assert not MerkleTrail.verify_proof(bad_proof)


def test_handoff_attestation_and_swarm_guard_end_to_end() -> None:
    priv, _ = AttestationEngine.generate_keypair()
    cfg = SwarmGuardConfig(
        enabled=True,
        attestation_enabled=True,
        signing_key_bytes=priv,
        key_id="swarm-key-1",
        max_tool_invocations=5,
        tool_policies=[
            ToolPolicyRule(tool_name="rm_rf", decision=PolicyDecision.DENY),
        ],
    )
    # Private key must never appear in serialized config or repr
    assert "signing_key_bytes" not in cfg.model_dump()

    guard = SwarmGuard(cfg)
    res = guard.evaluate_tool_call(
        tool_name="web_search",
        tool_arguments={"query": "crewai"},
        agent_id="researcher",
        task_id="task-1",
    )
    assert res.decision == PolicyDecision.ALLOW

    handoff = guard.record_handoff(
        sending_agent_id="researcher",
        receiving_agent_id="analyst",
        parent_task_id="task-1",
        child_task_id="task-2",
        metadata={"note": "analyze findings"},
    )
    assert isinstance(handoff, HandoffReceipt)
    assert handoff.signature is not None

    with pytest.raises(PolicyDeniedError):
        guard.evaluate_tool_call(tool_name="rm_rf", agent_id="analyst")

    assert guard.verify_trail() is True
    assert len(guard.receipts) == 3


def test_cumulative_usage_delta_and_identical_agent_roles() -> None:
    cfg = SwarmGuardConfig(
        enabled=True,
        max_cumulative_spend=Decimal("1.00"),
        model_pricing={
            "gpt-4o": ModelPricing(
                prompt_cost_per_1k=Decimal("0.010"),
                completion_cost_per_1k=Decimal("0.020"),
            )
        },
    )
    guard = SwarmGuard(cfg)

    # First snapshot for agent-uuid-1: 1000 prompt, 500 completion -> 0.010 + 0.010 = 0.020
    rec1 = guard.record_cumulative_usage(
        source_id="agent-uuid-1",
        model="gpt-4o",
        usage={"prompt_tokens": 1000, "completion_tokens": 500},
        agent_id="researcher",
    )
    assert rec1 is not None
    assert rec1.cost == Decimal("0.020")

    # Repeated identical snapshot must be a no-op
    assert (
        guard.record_cumulative_usage(
            source_id="agent-uuid-1",
            model="gpt-4o",
            usage={"prompt_tokens": 1000, "completion_tokens": 500},
            agent_id="researcher",
        )
        is None
    )

    # Updated cumulative snapshot (1500 prompt, 500 completion) charges only delta (500 prompt -> 0.005)
    rec2 = guard.record_cumulative_usage(
        source_id="agent-uuid-1",
        model="gpt-4o",
        usage={"prompt_tokens": 1500, "completion_tokens": 500},
        agent_id="researcher",
    )
    assert rec2 is not None
    assert rec2.cost == Decimal("0.005")

    # Second agent with identical role "researcher" but distinct source_id "agent-uuid-2"
    rec3 = guard.record_cumulative_usage(
        source_id="agent-uuid-2",
        model="gpt-4o",
        usage={"prompt_tokens": 1000, "completion_tokens": 0},
        agent_id="researcher",
    )
    assert rec3 is not None
    assert rec3.cost == Decimal("0.010")
    assert guard.governor.spend.cumulative_spend == Decimal("0.035")


def test_handoff_attempted_decision_distinction() -> None:
    priv, _ = AttestationEngine.generate_keypair()
    cfg = SwarmGuardConfig(
        enabled=True,
        attestation_enabled=True,
        signing_key_bytes=priv,
    )
    guard = SwarmGuard(cfg)
    h = guard.record_handoff(
        sending_agent_id="manager",
        receiving_agent_id="worker",
        decision="handoff_attempted",
    )
    assert h.decision == "handoff_attempted"
    assert guard.verify_trail() is True

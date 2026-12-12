"""
CrewAI security module.

This module provides security-related functionality for CrewAI, including:
- Fingerprinting for component identity and tracking
- Security configuration for controlling access and permissions
- Swarm Guard for pre-flight task attestation, execution governance, and spend containment
"""

from crewai.security.attestation import (
    AttestationEngine,
    ExecutionReceipt,
    HandoffReceipt,
)
from crewai.security.exceptions import (
    ApprovalRequiredError,
    AttestationError,
    BudgetExhaustedError,
    ExecutionTimeoutError,
    IterationLimitError,
    MissingSigningKeyError,
    MissingUsageError,
    PolicyDeniedError,
    ReceiptIntegrityError,
    RetryLimitError,
    SignatureVerificationError,
    SwarmGuardConfigError,
    SwarmGuardError,
)
from crewai.security.execution_governor import ExecutionGovernor
from crewai.security.fingerprint import Fingerprint
from crewai.security.merkle import MerkleProof, MerkleTrail
from crewai.security.policy_engine import (
    PolicyEngine,
    PolicyEvaluationContext,
    PolicyEvaluationResult,
)
from crewai.security.security_config import SecurityConfig
from crewai.security.spend_containment import SpendContainment, SpendRecord
from crewai.security.swarm_guard import SwarmGuard
from crewai.security.swarm_guard_config import (
    ModelPricing,
    PolicyDecision,
    SwarmGuardConfig,
    ToolPolicyRule,
)


__all__ = [
    "ApprovalRequiredError",
    "AttestationEngine",
    "AttestationError",
    "BudgetExhaustedError",
    "ExecutionGovernor",
    "ExecutionReceipt",
    "ExecutionTimeoutError",
    "Fingerprint",
    "HandoffReceipt",
    "IterationLimitError",
    "MerkleProof",
    "MerkleTrail",
    "MissingSigningKeyError",
    "MissingUsageError",
    "ModelPricing",
    "PolicyDecision",
    "PolicyDeniedError",
    "PolicyEngine",
    "PolicyEvaluationContext",
    "PolicyEvaluationResult",
    "ReceiptIntegrityError",
    "RetryLimitError",
    "SecurityConfig",
    "SignatureVerificationError",
    "SpendContainment",
    "SpendRecord",
    "SwarmGuard",
    "SwarmGuardConfig",
    "SwarmGuardConfigError",
    "SwarmGuardError",
    "ToolPolicyRule",
]

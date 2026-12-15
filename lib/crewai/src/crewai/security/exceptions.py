"""Exceptions for Swarm Guard execution governance and attestation."""

from __future__ import annotations


class SwarmGuardError(Exception):
    """Base exception for all Swarm Guard errors."""


class SwarmGuardConfigError(SwarmGuardError, ValueError):
    """Raised when Swarm Guard configuration is invalid."""


class PolicyDeniedError(SwarmGuardError):
    """Raised when a tool invocation or operation is denied by policy."""

    def __init__(self, message: str, *, tool_name: str | None = None, reason: str | None = None) -> None:
        super().__init__(message)
        self.tool_name = tool_name
        self.reason = reason or message


class ApprovalRequiredError(SwarmGuardError):
    """Raised when an operation requires explicit approval before execution."""

    def __init__(self, message: str, *, tool_name: str | None = None, reason: str | None = None) -> None:
        super().__init__(message)
        self.tool_name = tool_name
        self.reason = reason or message


class BudgetExhaustedError(SwarmGuardError):
    """Raised when a cumulative, task, or agent spend ceiling is exceeded."""


class IterationLimitError(SwarmGuardError):
    """Raised when maximum execution iterations are exceeded."""


class RetryLimitError(SwarmGuardError):
    """Raised when maximum retry attempts are exceeded."""


class ExecutionTimeoutError(SwarmGuardError):
    """Raised when maximum wall-clock execution duration is exceeded."""


class MissingUsageError(SwarmGuardError):
    """Raised when usage metrics are unavailable and strict accounting is enabled."""


class AttestationError(SwarmGuardError):
    """Base exception for cryptographic attestation and Merkle trail errors."""


class MissingSigningKeyError(AttestationError):
    """Raised when a required Ed25519 signing or verification key is missing."""


class SignatureVerificationError(AttestationError):
    """Raised when an Ed25519 signature verification fails."""


class ReceiptIntegrityError(AttestationError):
    """Raised when a receipt or Merkle trail fails integrity verification."""

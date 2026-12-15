"""Ed25519 cryptographic attestation and verifiable handoff receipts."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)
from pydantic import BaseModel, Field

from crewai.security.exceptions import (
    MissingSigningKeyError,
    SignatureVerificationError,
)
from crewai.security.merkle import canonical_json, sha256_hex


ReceiptType = Literal[
    "tool_invocation",
    "task_execution",
    "agent_handoff",
    "execution_complete",
    "execution_failed",
]


class ExecutionReceipt(BaseModel):
    """Cryptographically verifiable execution receipt."""

    receipt_id: str = Field(default_factory=lambda: str(uuid4()))
    receipt_type: ReceiptType
    agent_id: str | None = None
    task_id: str | None = None
    crew_id: str | None = None
    tool_name: str | None = None
    decision: str | None = None
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    parent_receipt_id: str | None = None
    previous_receipt_hash: str | None = None
    policy_context_hash: str | None = None
    arguments_hash: str | None = None
    key_id: str | None = None
    signature: str | None = None

    def signable_payload(self) -> bytes:
        """Return canonical JSON bytes of all fields except ``signature``."""
        data = self.model_dump(exclude={"signature"})
        return canonical_json(data)

    def content_hash(self) -> str:
        """Return SHA-256 hex digest of the signable payload."""
        return sha256_hex(self.signable_payload())


class HandoffReceipt(ExecutionReceipt):
    """Verifiable receipt for agent-to-agent task delegation/handoff."""

    receipt_type: ReceiptType = "agent_handoff"
    sending_agent_id: str
    receiving_agent_id: str
    parent_task_id: str | None = None
    child_task_id: str | None = None
    handoff_metadata_hash: str | None = None


class AttestationEngine:
    """Manages Ed25519 signing keys, receipt signing, and signature verification."""

    def __init__(
        self,
        *,
        signing_key_bytes: bytes | None = None,
        public_key_bytes: bytes | None = None,
        key_id: str | None = None,
    ) -> None:
        self._private_key: Ed25519PrivateKey | None = None
        self._public_keys: dict[str, Ed25519PublicKey] = {}
        self._active_key_id: str = key_id or "default"

        if signing_key_bytes is not None:
            self._private_key = Ed25519PrivateKey.from_private_bytes(signing_key_bytes)
            pub = self._private_key.public_key()
            self._public_keys[self._active_key_id] = pub
        elif public_key_bytes is not None:
            self._public_keys[self._active_key_id] = Ed25519PublicKey.from_public_bytes(
                public_key_bytes
            )

    @property
    def active_key_id(self) -> str:
        return self._active_key_id

    @staticmethod
    def generate_keypair() -> tuple[bytes, bytes]:
        """Generate a fresh (private_seed_32b, public_key_32b) Ed25519 keypair."""
        priv = Ed25519PrivateKey.generate()
        priv_bytes = priv.private_bytes(
            encoding=Encoding.Raw,
            format=PrivateFormat.Raw,
            encryption_algorithm=NoEncryption(),
        )
        pub_bytes = priv.public_key().public_bytes(
            encoding=Encoding.Raw,
            format=PublicFormat.Raw,
        )
        return priv_bytes, pub_bytes

    def register_public_key(self, key_id: str, public_key_bytes: bytes) -> None:
        """Register a public key for verification under ``key_id``."""
        self._public_keys[key_id] = Ed25519PublicKey.from_public_bytes(public_key_bytes)

    def rotate_key(self, new_key_id: str, new_signing_key_bytes: bytes) -> None:
        """Rotate the active signing key while retaining previous public keys."""
        priv = Ed25519PrivateKey.from_private_bytes(new_signing_key_bytes)
        self._private_key = priv
        self._active_key_id = new_key_id
        self._public_keys[new_key_id] = priv.public_key()

    def get_public_key_bytes(self, key_id: str | None = None) -> bytes | None:
        """Return raw 32-byte public key for ``key_id`` (or active key)."""
        kid = key_id or self._active_key_id
        pub = self._public_keys.get(kid)
        if pub is None:
            return None
        return pub.public_bytes(encoding=Encoding.Raw, format=PublicFormat.Raw)

    def sign_receipt(self, receipt: ExecutionReceipt) -> ExecutionReceipt:
        """Sign ``receipt`` in-place (setting ``key_id`` and ``signature``) and return it."""
        if self._private_key is None:
            raise MissingSigningKeyError(
                "Cannot sign receipt: no Ed25519 private signing key configured."
            )
        receipt.key_id = self._active_key_id
        payload = receipt.signable_payload()
        sig_bytes = self._private_key.sign(payload)
        receipt.signature = base64.b64encode(sig_bytes).decode("ascii")
        return receipt

    def verify_receipt(
        self,
        receipt: ExecutionReceipt,
        *,
        public_key_bytes: bytes | None = None,
        raise_on_error: bool = False,
    ) -> bool:
        """Verify the Ed25519 signature of ``receipt``."""
        if not receipt.signature:
            if raise_on_error:
                raise SignatureVerificationError("Receipt has no signature.")
            return False

        pub: Ed25519PublicKey | None = None
        if public_key_bytes is not None:
            pub = Ed25519PublicKey.from_public_bytes(public_key_bytes)
        elif receipt.key_id and receipt.key_id in self._public_keys:
            pub = self._public_keys[receipt.key_id]
        elif self._active_key_id in self._public_keys:
            pub = self._public_keys[self._active_key_id]

        if pub is None:
            if raise_on_error:
                raise MissingSigningKeyError(
                    f"No public key available for key_id={receipt.key_id!r}."
                )
            return False

        try:
            sig_bytes = base64.b64decode(receipt.signature.encode("ascii"), validate=True)
            pub.verify(sig_bytes, receipt.signable_payload())
            return True
        except (InvalidSignature, ValueError) as exc:
            if raise_on_error:
                raise SignatureVerificationError(
                    f"Invalid Ed25519 signature for receipt {receipt.receipt_id}: {exc}"
                ) from exc
            return False

    def create_handoff_receipt(
        self,
        *,
        sending_agent_id: str,
        receiving_agent_id: str,
        parent_task_id: str | None = None,
        child_task_id: str | None = None,
        crew_id: str | None = None,
        parent_receipt_id: str | None = None,
        previous_receipt_hash: str | None = None,
        metadata: dict[str, Any] | None = None,
        sign: bool = True,
    ) -> HandoffReceipt:
        """Create (and optionally sign) an agent-to-agent handoff receipt."""
        if not sending_agent_id or not receiving_agent_id:
            raise ValueError("Both sending_agent_id and receiving_agent_id are required.")
        metadata_hash = sha256_hex(canonical_json(metadata)) if metadata is not None else None
        receipt = HandoffReceipt(
            agent_id=sending_agent_id,
            task_id=parent_task_id,
            crew_id=crew_id,
            sending_agent_id=sending_agent_id,
            receiving_agent_id=receiving_agent_id,
            parent_task_id=parent_task_id,
            child_task_id=child_task_id,
            parent_receipt_id=parent_receipt_id,
            previous_receipt_hash=previous_receipt_hash,
            handoff_metadata_hash=metadata_hash,
            decision="handoff",
        )
        if sign:
            self.sign_receipt(receipt)
        return receipt

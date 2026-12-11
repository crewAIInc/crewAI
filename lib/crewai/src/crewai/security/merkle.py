"""Deterministic canonical serialization and Merkle-based execution trails."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field


def canonical_json(obj: Any) -> bytes:
    """Serialize an object to deterministic, canonical UTF-8 JSON bytes."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def _hash_pair(left: str, right: str) -> str:
    return hashlib.sha256(f"{left}:{right}".encode("ascii")).hexdigest()


class MerkleProof(BaseModel):
    """Inclusion proof for a leaf in a MerkleTrail."""

    leaf_hash: str
    leaf_index: int = Field(ge=0)
    siblings: list[tuple[Literal["left", "right"], str]] = Field(default_factory=list)
    root: str


class MerkleTrail:
    """Append-only SHA-256 binary Merkle tree for ordered execution records.

    Note: A Merkle tree proves ordering and integrity of recorded leaves relative
    to a root hash; it does not by itself prove authenticity without digital
    signatures.
    """

    def __init__(self) -> None:
        self._leaves: list[str] = []

    @property
    def leaves(self) -> list[str]:
        """Return a copy of the leaf hashes in insertion order."""
        return list(self._leaves)

    def __len__(self) -> int:
        return len(self._leaves)

    def append(self, record_bytes: bytes) -> str:
        """Hash ``record_bytes`` as a new leaf and append it to the trail."""
        leaf_hash = sha256_hex(record_bytes)
        self._leaves.append(leaf_hash)
        return leaf_hash

    def root(self) -> str | None:
        """Compute the deterministic Merkle root, or None if the trail is empty."""
        if not self._leaves:
            return None
        level = list(self._leaves)
        while len(level) > 1:
            if len(level) % 2 == 1:
                level.append(level[-1])
            next_level: list[str] = []
            for i in range(0, len(level), 2):
                next_level.append(_hash_pair(level[i], level[i + 1]))
            level = next_level
        return level[0]

    def get_proof(self, index: int) -> MerkleProof:
        """Generate a Merkle inclusion proof for the leaf at ``index``."""
        if index < 0 or index >= len(self._leaves):
            raise IndexError(f"Leaf index {index} out of range (0..{len(self._leaves) - 1})")

        siblings: list[tuple[Literal["left", "right"], str]] = []
        level = list(self._leaves)
        idx = index

        while len(level) > 1:
            if len(level) % 2 == 1:
                level.append(level[-1])
            if idx % 2 == 0:
                siblings.append(("right", level[idx + 1]))
            else:
                siblings.append(("left", level[idx - 1]))
            level = [_hash_pair(level[i], level[i + 1]) for i in range(0, len(level), 2)]
            idx //= 2

        root_hash = level[0]
        return MerkleProof(
            leaf_hash=self._leaves[index],
            leaf_index=index,
            siblings=siblings,
            root=root_hash,
        )

    @staticmethod
    def verify_proof(proof: MerkleProof) -> bool:
        """Verify a Merkle inclusion proof against its claimed root."""
        current = proof.leaf_hash
        for direction, sibling_hash in proof.siblings:
            if direction == "right":
                current = _hash_pair(current, sibling_hash)
            else:
                current = _hash_pair(sibling_hash, current)
        return current == proof.root

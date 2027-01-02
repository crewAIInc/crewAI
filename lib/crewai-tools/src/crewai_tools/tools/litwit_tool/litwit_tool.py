"""LitWit tools for CrewAI: timestamping notary (proof of existence)."""

import json
import os
from typing import List, Optional, Type

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field


class LitWitVerifyInput(BaseModel):
    content_hash: str = Field(
        ...,
        description="SHA-256 hex digest (64 lowercase hex characters) "
        "to check against the public LitWit log",
    )


class LitWitVerifyTool(BaseTool):
    name: str = "LitWit Verify"
    description: str = (
        "Check whether a SHA-256 hash has been timestamped in the public "
        "LitWit log (proof of existence for written work and seller "
        "manifests). Free, no account or API key."
    )
    args_schema: Type[BaseModel] = LitWitVerifyInput
    package_dependencies: List[str] = ["litwit"]
    env_vars: List[EnvVar] = []

    def _run(self, content_hash: str) -> str:
        try:
            import litwit
        except ImportError:
            return "Error: litwit is not installed. Run: pip install litwit"
        try:
            return json.dumps(litwit.verify(content_hash))
        except Exception as exc:  # noqa: BLE001 - surface as tool output
            return f"Error: {exc}"


class LitWitAttestInput(BaseModel):
    text: str = Field(
        ...,
        description="Exact text to timestamp; only its SHA-256 hash "
        "leaves the machine",
    )
    title: str = Field(..., description="Title of the work being attested")
    author_label: Optional[str] = Field(
        None, description="Optional pen name to record in the log"
    )


class LitWitAttestTool(BaseTool):
    name: str = "LitWit Attest"
    description: str = (
        "Timestamp written work or a seller manifest: submit text, "
        "receive a tamper-evident, hash-chained receipt from the public "
        "LitWit log. Costs $0.05 USDC on Base via x402, paid from the "
        "wallet in LITWIT_PRIVATE_KEY. Only the SHA-256 hash is sent; "
        "the service never sees the text."
    )
    args_schema: Type[BaseModel] = LitWitAttestInput
    package_dependencies: List[str] = ["litwit[pay]"]
    env_vars: List[EnvVar] = [
        EnvVar(
            name="LITWIT_PRIVATE_KEY",
            description="Private key of a Base wallet holding USDC, "
            "used to pay $0.05 per attestation via x402",
            required=True,
        ),
    ]

    def _run(
        self, text: str, title: str, author_label: Optional[str] = None
    ) -> str:
        private_key = os.environ.get("LITWIT_PRIVATE_KEY")
        if not private_key:
            return "Error: LITWIT_PRIVATE_KEY environment variable is not set."
        try:
            import litwit
        except ImportError:
            return 'Error: litwit is not installed. Run: pip install "litwit[pay]"'
        try:
            receipt = litwit.attest(
                litwit.hash_text(text), title, private_key, author_label
            )
            return json.dumps(receipt)
        except Exception as exc:  # noqa: BLE001 - surface as tool output
            return f"Error: {exc}"

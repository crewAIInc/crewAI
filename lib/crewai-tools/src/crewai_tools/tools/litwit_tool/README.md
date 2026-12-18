# LitWit Tools

Timestamping notary for written work and seller manifests (proof of
existence). Submit a SHA-256 hash, receive a tamper-evident,
hash-chained receipt in a public append-only log. Verification is free
forever; attestation costs $0.05 USDC on Base via x402. No account, no
API key — the service never sees your work, only its fingerprint.

## Installation

```bash
pip install "crewai-tools[litwit]"
# attestation also needs the x402 payment extra:
pip install "litwit[pay]"
```

## Usage

```python
from crewai_tools import LitWitVerifyTool, LitWitAttestTool

verify_tool = LitWitVerifyTool()   # free, no credentials
attest_tool = LitWitAttestTool()   # needs LITWIT_PRIVATE_KEY
```

Set `LITWIT_PRIVATE_KEY` to the private key of a Base wallet holding
USDC; each attestation pays $0.05 via x402. Payment terms are verified
before paying and a payment is attempted at most once.

Service: https://www.pennypress.org/witness ·
Package: https://pypi.org/project/litwit/

# Kim Doosi Agent API Tools

Pay-per-call APIs for Korean web data and agent endpoint verification,
settled in USDC on Base via [x402](https://docs.x402.org). No account and
no API key: every tool is **sample-first** and calls the free `?sample=1`
endpoint by default (schema + example response).

Catalog: https://kimdoosi.com/agent/apis.json

| Tool | Endpoint | Price/call |
|---|---|---|
| `KimDoosiReadTool` | `GET /api/agent/read?url=` | $0.002 |
| `KimDoosiKoreaSearchTool` | `GET /api/agent/korea-search?q=` | $0.003 ($0.005 with `read=1`) |
| `KimDoosiTrustTool` | `GET /api/agent/trust?url=` | $0.01 |
| `KimDoosiRecommendTool` | `GET /api/agent/recommend?need=` | $0.01 |
| `KimDoosiKrRiskTool` | `GET /api/agent/kr-risk?symbol=` | $0.02 |
| `KimDoosiKimchiRegimeTool` | `GET /api/agent/kimchi-regime?symbol=` | $0.01 |
| `KimDoosiCounterpartyTool` | `GET /api/agent/counterparty?domain=` | $0.02 |
| `KimDoosiDeliveryVerdictTool` | `GET /api/agent/delivery-verdict?tx=` | $0.02 |
| `KimDoosiKrEventsTool` | `GET /api/agent/kr-events` | $0.01 |

## Paid calls (optional)

Set `KIMDOOSI_X402_PRIVATE_KEY` to a Base wallet key funded with USDC,
install `eth-account`, and pass `sample=False`. The client refuses to sign
above the catalog price cap. Failed / no-result calls are never charged.

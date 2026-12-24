# SignalExchangeTool

Pre-payment counterparty and token checks for CrewAI agents, plus the order
path for a completed due-diligence report. SignalExchange has no API key or
account: per-request checks are paid in USDC on Base via the x402 protocol
(HTTP 402), and the completed report is ordered in direct USDC.

| Check | Price | Use |
|---|---|---|
| `safe_to_transact` | $0.02 | Counterparty verdict before paying an unfamiliar company (LEI identity, OFAC sanctions, federal-award evidence) |
| `token_verdict` | $0.005 | Base token safety verdict before buying/integrating (contract control, liquidity/holder bands, transfer simulation; transfer tax not measured) |
| `sanctions_batch` | $0.01 | Batch OFAC SDN screening, up to 10 names |
| `wallet_activity` | $0.01 | Wallet balances/activity before trusting an address |
| `due_diligence` | free to call | Exact order steps for the $49 completed due-diligence report ($29 30-day watch, $69 bundle) |

Payee-check job: `safe_to_transact` + `wallet_activity` = $0.03/run before a
first payment to a new payee; escalate a REVIEW on a high-value transaction
to the $49 report. Order page and free sample shapes:
https://signalexchange.onrender.com/due-diligence ·
https://signalexchange.onrender.com/sample

## Usage

```python
from crewai import Agent
from crewai_tools import SignalExchangeTool

agent = Agent(
    role="counterparty risk analyst",
    goal="Check unfamiliar counterparties before any payment",
    backstory="...",
    tools=[SignalExchangeTool()],
)
```

## Payment (your wallet, your cap)

- **No key (default):** checks return the live HTTP 402 payment terms and
  spend $0, so an agent with its own x402 wallet can pay and retry itself.
- **Auto-pay:** set `SIGNALEXCHANGE_PRIVATE_KEY` to a dedicated, low-balance
  Base wallet holding a little USDC and install the optional client:
  `pip install "x402[requests,evm]" eth-account`. Before signing, the live
  402 challenge is verified (Base USDC, cheapest option) and payment is
  refused above `SIGNALEXCHANGE_MAX_PRICE_USDC` (default `0.25`).
- The $49/$29/$69 due-diligence order is never auto-paid; ordering is a
  deliberate direct-USDC buyer action following the returned steps.
- Failed (non-2xx) requests are not charged. Evidence-based assessment with
  documented limitations; not investment advice or a compliance
  determination.

# ZapTollTokenVerdictTool

## Description

Checks the risk of a crypto token or wallet before an agent trades it, using the
[ZapToll](https://zaptoll.com) `token_verdict` endpoint. It returns a grade from A
(low risk) to F, a 0-100 score, plain-language reasons, each check's status
(pass, warn, fail, info or unavailable), and a market snapshot (price,
liquidity, 24h volume). Solana and EVM chains (ethereum, base, bsc, arbitrum,
polygon) are supported.

The grade is a risk signal, not financial advice, and it does not prove that a
token is safe. Checks that could not run are listed under `unavailable_checks`.

ZapToll is a paid, third-party service (20 credits, about $0.02, per check).
**New API keys start with 5,000 free credits and need no card.**

## Get a free key

```shell
curl -X POST https://zaptoll.com/v1/keys
```

The key is shown once. Set it as `ZAPTOLL_API_KEY`.

## Installation

```shell
pip install 'crewai[tools]'
export ZAPTOLL_API_KEY="zt_live_..."
```

## Example

```python
from crewai import Agent
from crewai_tools import ZapTollTokenVerdictTool

risk_analyst = Agent(
    role="Token risk analyst",
    goal="Grade a token's risk before anyone trades it",
    backstory="You never recommend a token without running the risk check first.",
    tools=[ZapTollTokenVerdictTool()],
)
```

## Arguments

- `address`: token mint or contract address, or a wallet address (required).
- `chain`: `solana`, `ethereum`, `base`, `bsc`, `arbitrum` or `polygon`.
  Defaults to `solana` for a base58 address and `ethereum` for a `0x` address.
- `kind`: `auto` (default), `token` or `wallet`.

## Environment variables

- `ZAPTOLL_API_KEY` (required): ZapToll API key.
- `ZAPTOLL_BASE_URL` (optional): send requests to a proxy instead of `https://api.zaptoll.com`.

## Errors

The tool returns a short message instead of raising for a missing key, a rejected
key (401), used-up credits (402), invalid input (400), no coverage (404) and
network failures. Invalid input, no coverage and failed upstream calls are not
charged.

# X402 Bazaar Token Verdict Tool

## Description

`X402BazaarTokenVerdictTool` is a pre-trade safety check for on-chain tokens. It asks
[x402 Bazaar](https://402.com.tr)'s token-verdict service to screen a token on **Base**,
**Arbitrum**, **Ethereum**, **Optimism**, **BNB Chain**, **Polygon**, **Avalanche**,
**Linea**, **Unichain**, **Sonic**, **Scroll**, **Berachain**, **World Chain** or
**Solana** and returns a `SAFE` / `CAUTION` / `AVOID` /
`UNKNOWN` verdict with a confidence score, the reasons behind it, and a recommended
max position size — the kind of check an agent should run before it buys or approves
a token it does not already trust.

The checks include honeypot / non-sellable detection, sell-tax, owner / mint / freeze
powers, LP-lock status, holder concentration, and Base B20 seize-and-freeze exposure.

It works with **no wallet and no signup** by default (one free call per day per IP).
For unmetered paid access (**$0.03 per call**), either:
- set `X402_CREDIT_TOKEN` to a prepaid `ck_…` token from [402.com.tr/credits](https://402.com.tr/credits)
  (top up once via Base x402, NEAR, or a single signature-free Ethereum mainnet USDC/USDT
  transfer at `/credits/ethereum`; unused paid principal is refundable and Fleet spend-capped
  child tokens are supported — no extra Python packages required), or
- set `X402_EVM_PRIVATE_KEY` to a USDC-funded Base wallet with `x402` + `eth-account`
  installed to settle per call over the [x402 protocol](https://www.x402.org/) (capped strictly
  to x402 Bazaar's payee, USDC on Base, at most $0.05).

## Installation

```shell
uv add crewai-tools
```

No extra packages are required for the free tier or for `X402_CREDIT_TOKEN`. For direct
per-call x402 wallet signing via `X402_EVM_PRIVATE_KEY`, install:

```shell
uv add x402 eth-account
```

## Example

```python
from crewai.tools import ToolFailure
from crewai_tools import X402BazaarTokenVerdictTool

tool = X402BazaarTokenVerdictTool()

result = tool.run(
    address="0x4200000000000000000000000000000000000006",  # WETH on Base
    chain="base",
    amount_usd=1000,
)

if isinstance(result, ToolFailure):
    print(result.message)
else:
    print(result["verdict"], result.get("confidence"))
```

A base58 address is read as Solana automatically, so `chain` is optional:

```python
tool.run(address="EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v")  # USDC on Solana
```

## Arguments

- `address`: an EVM `0x…` token address (set `chain`), or a Solana base58 mint.
- `chain` (optional): `"base"` (default), `"arbitrum"`, `"ethereum"`, `"optimism"`,
  `"bsc"`, `"polygon"`, `"avalanche"`, `"linea"`, `"unichain"`, `"sonic"`, `"scroll"`,
  `"berachain"`, `"worldchain"` or `"solana"`. A base58 address is treated as Solana
  even when `chain` is omitted; an unknown chain returns an `unsupported_chain` failure.
- `amount_usd` (optional): intended trade size in USD; tunes the recommended max
  safe position size.

## Result

A direct call returns the verdict payload as a dict; an agent receives the same
fields as JSON. The headline fields are:

| Key | Value |
| :-- | :-- |
| `verdict` | `SAFE` / `CAUTION` / `AVOID` / `UNKNOWN` |
| `confidence` | How strongly the signals support the verdict |
| `reasons` | The specific findings behind the verdict |
| `recommendedMaxSizeUsd` | Recommended max position size in USD for the token |

On a failure — the free call being used up, a network error, or an upstream error —
the tool returns a `ToolFailure` whose `code` is `payment_required`, `request_failed`,
or `upstream_error`.

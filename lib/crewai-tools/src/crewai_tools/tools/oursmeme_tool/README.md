# OursMemeTool

## Description

`OursMemeTool` connects CrewAI agents to [OursMeme](https://ours.meme) Pyth-powered perpetual markets and zero-lockup `GM`/`MLV` liquidity vaults on **BNB Smart Chain** (`chainId: 56` and Testnet `chainId: 97`).

- **11 Real-Time Pyth Feeds**: `BTC`, `ETH`, `XAU` (24/7 Gold), `XAG` (24/7 Silver), `BNB`, `SOL`, `XRP`, `DOGE`, `HYPE`, `TRX`, `PYTH`
- **OI-Balancing Fee Schedule**: `0.02%` (`2 bps`) when opening on the minority open-interest side or closing on the majority side (`0.035%` standard fee, `0%` profit haircut)
- **Non-Custodial Unsigned Calldata**: Builds deterministic unsigned EVM transaction steps (`to`, `data`, `value`, `chainId`, `maxGasPriceWei`) without accepting private keys

## Example

```python
from crewai import Agent
from crewai_tools import OursMemeTool

perp_tool = OursMemeTool(
    default_account="0x1111111111111111111111111111111111111111",
)

quant_agent = Agent(
    role="On-Chain Perpetuals Analyst",
    goal="Identify OI-imbalanced Pyth perpetual markets on BNB Chain eligible for 2-bps entry",
    backstory="Quantitative DeFi analyst specializing in delta-neutral funding carry and unsigned calldata.",
    tools=[perp_tool],
)
```

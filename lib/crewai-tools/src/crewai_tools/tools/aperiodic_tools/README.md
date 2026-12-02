# Aperiodic Tools

Tools for [Aperiodic](https://aperiodic.io), point-in-time market data for
perpetual futures on Binance, OKX and Hyperliquid: crypto, tokenized stocks,
indices and commodities, delisted contracts included. They wrap the
[`aperiodic`](https://pypi.org/project/aperiodic/) Python SDK.

| Tool | What it returns |
| --- | --- |
| `AperiodicSymbolSearchTool` | Symbol ids of an asset's perpetuals on each venue, with the first and last day of data |
| `AperiodicOHLCVTool` | OHLCV bars: the range as one bar and the latest bars |
| `AperiodicDerivativesTool` | `funding`, `open_interest`, `basis` or `derivative_price` |
| `AperiodicMetricsTool` | Order flow, trade size, impact, slippage, VWAP/TWAP, range, returns, ticks, runs, and L1/L2 order book metrics |

Each data tool returns a compact JSON summary (row count, first and last interval,
per-column statistics and the latest rows), not the full series.

## Installation

Requires Python 3.11 or later.

```shell
uv add 'aperiodic[pandas]'
```

## Authentication

Make an API key at [aperiodic.io/home/api](https://aperiodic.io/home/api) and set
`APERIODIC_API_KEY`, or pass `api_key=` to a tool. A free account key covers a fixed
sample of markets and dates; see [aperiodic.io/pricing](https://aperiodic.io/pricing).
Without a key the tools use Aperiodic's public preview, a small fixed sample
(listed at [aperiodic.io/catalog#preview](https://aperiodic.io/catalog#preview)).
API refusals come back as the tool's output, so the agent can correct its next call.

## Example

```python
from crewai import Agent
from crewai_tools import (
    AperiodicDerivativesTool,
    AperiodicMetricsTool,
    AperiodicOHLCVTool,
    AperiodicSymbolSearchTool,
)

analyst = Agent(
    role="Market microstructure analyst",
    goal="Answer questions about perpetual futures liquidity and order flow",
    backstory="You read Aperiodic data and report what it shows.",
    tools=[
        AperiodicSymbolSearchTool(),
        AperiodicOHLCVTool(),
        AperiodicDerivativesTool(),
        AperiodicMetricsTool(),
    ],
)
```

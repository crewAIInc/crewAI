from datetime import date
from typing import ClassVar

from pydantic import BaseModel, Field

from crewai_tools.tools.aperiodic_tools.aperiodic_base import (
    DEFAULT_LAST_ROWS,
    RANGE_HELP,
    SUMMARY_HELP,
    SYMBOL_HELP,
    AperiodicDataTool,
    AperiodicRangeInput,
    Dataset,
    MetricName,
    run_sync,
)


class AperiodicMetricsToolSchema(AperiodicRangeInput):
    """Input schema for AperiodicMetricsTool."""

    metric: MetricName = Field(
        ...,
        description=(
            "flow: taker buy/sell volume and counts, volume delta, flow toxicity, by "
            "order size. trade_size: volume and counts by order size. impact: price "
            "impact (Amihud, Kyle lambda). slippage: taker slippage in bps. vtwap: "
            "VWAP and TWAP. range: high-low range and price distribution. returns: "
            "realized volatility, jumps, autocorrelation. updownticks: uptick and "
            "downtick counts and volumes. run_structure: runs of same-side trades. "
            "l1_price: best bid/ask and mid. l1_imbalance: top-of-book imbalance. "
            "l1_liquidity: spread and top-of-book depth. l2_imbalance and "
            "l2_liquidity: order book imbalance and depth at several levels."
        ),
    )
    columns: list[str] | None = Field(
        default=None,
        description=(
            "Columns to summarize. Left out, the first 8 are summarized and the "
            "result lists all column names."
        ),
    )


class AperiodicMetricsTool(AperiodicDataTool):
    """Order flow, liquidity and market microstructure metrics of a perpetual."""

    name: str = "aperiodic_metrics"
    description: str = (
        "Get order flow, liquidity and market microstructure metrics for a "
        "perpetual futures contract from Aperiodic, computed per interval from "
        "trades and the order book (see metric). Datasets have many columns: pass "
        "columns to pick the ones you need (the result lists all of them). "
        f"{SUMMARY_HELP} {SYMBOL_HELP} {RANGE_HELP}"
    )
    args_schema: type[BaseModel] = AperiodicMetricsToolSchema
    dataset: ClassVar[Dataset] = "metrics"

    def _run(
        self,
        metric: str,
        exchange: str,
        symbol: str,
        start_date: date,
        end_date: date,
        interval: str = "1h",
        timestamp: str = "exchange",
        last_n: int = DEFAULT_LAST_ROWS,
        columns: list[str] | None = None,
    ) -> str:
        return run_sync(
            self._arun(
                metric=metric,
                exchange=exchange,
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                interval=interval,
                timestamp=timestamp,
                last_n=last_n,
                columns=columns,
            )
        )

    async def _arun(
        self,
        metric: str,
        exchange: str,
        symbol: str,
        start_date: date,
        end_date: date,
        interval: str = "1h",
        timestamp: str = "exchange",
        last_n: int = DEFAULT_LAST_ROWS,
        columns: list[str] | None = None,
    ) -> str:
        return await self._summarize(
            metric=metric,
            exchange=exchange,
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            interval=interval,
            timestamp=timestamp,
            last_n=last_n,
            columns=columns,
        )

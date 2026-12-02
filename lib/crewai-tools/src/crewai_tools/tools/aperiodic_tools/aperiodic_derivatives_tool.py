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
    DerivativeMetricName,
    run_sync,
)


class AperiodicDerivativesToolSchema(AperiodicRangeInput):
    """Input schema for AperiodicDerivativesTool."""

    metric: DerivativeMetricName = Field(
        ...,
        description=(
            "funding: funding rate. open_interest: open interest in contracts and "
            "notional. basis: perpetual vs index price, also in bps. "
            "derivative_price: last, mark and index prices."
        ),
    )
    columns: list[str] | None = Field(
        default=None,
        description=("Columns to summarize; all of them when left out."),
    )


class AperiodicDerivativesTool(AperiodicDataTool):
    """Funding rate, open interest, basis and mark/index prices of a perpetual."""

    name: str = "aperiodic_derivatives"
    description: str = (
        "Get derivatives data for a perpetual futures contract from Aperiodic: "
        "funding (funding rate), open_interest (contracts and notional), basis "
        "(perpetual vs index price) or derivative_price (last, mark and index "
        f"prices). {SUMMARY_HELP} {SYMBOL_HELP} {RANGE_HELP}"
    )
    args_schema: type[BaseModel] = AperiodicDerivativesToolSchema
    dataset: ClassVar[Dataset] = "derivatives"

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

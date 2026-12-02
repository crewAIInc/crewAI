from datetime import date
from typing import ClassVar

from pydantic import BaseModel

from crewai_tools.tools.aperiodic_tools.aperiodic_base import (
    DEFAULT_LAST_ROWS,
    RANGE_HELP,
    SUMMARY_HELP,
    SYMBOL_HELP,
    AperiodicDataTool,
    AperiodicRangeInput,
    Dataset,
    run_sync,
)


class AperiodicOHLCVToolSchema(AperiodicRangeInput):
    """Input schema for AperiodicOHLCVTool."""


class AperiodicOHLCVTool(AperiodicDataTool):
    """OHLCV price bars for a perpetual futures contract, from Aperiodic."""

    name: str = "aperiodic_ohlcv"
    description: str = (
        "Get OHLCV price bars for a perpetual futures contract from Aperiodic: "
        "crypto, tokenized stocks, indices and commodities on Binance, OKX and "
        "Hyperliquid, delisted contracts included. The result's period block is the "
        "whole range as one bar (open, high, low, close, change_pct, volume). "
        f"{SUMMARY_HELP} {SYMBOL_HELP} {RANGE_HELP}"
    )
    args_schema: type[BaseModel] = AperiodicOHLCVToolSchema
    dataset: ClassVar[Dataset] = "ohlcv"

    def _run(
        self,
        exchange: str,
        symbol: str,
        start_date: date,
        end_date: date,
        interval: str = "1h",
        timestamp: str = "exchange",
        last_n: int = DEFAULT_LAST_ROWS,
    ) -> str:
        return run_sync(
            self._arun(
                exchange=exchange,
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                interval=interval,
                timestamp=timestamp,
                last_n=last_n,
            )
        )

    async def _arun(
        self,
        exchange: str,
        symbol: str,
        start_date: date,
        end_date: date,
        interval: str = "1h",
        timestamp: str = "exchange",
        last_n: int = DEFAULT_LAST_ROWS,
    ) -> str:
        return await self._summarize(
            metric=None,
            exchange=exchange,
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            interval=interval,
            timestamp=timestamp,
            last_n=last_n,
        )

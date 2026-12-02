import asyncio
import json
import time
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr

from crewai_tools.tools.aperiodic_tools.aperiodic_base import (
    EXCHANGES,
    MAX_SEARCH_RESULTS,
    AperiodicBaseTool,
    AperiodicToolError,
    Coverage,
    ExchangeName,
    fetch_coverage,
    fetch_symbols,
    run_sync,
)
from crewai_tools.tools.aperiodic_tools.aperiodic_symbols import find_matches


class AperiodicSymbolSearchToolSchema(BaseModel):
    """Input schema for AperiodicSymbolSearchTool."""

    query: str = Field(
        ...,
        min_length=1,
        description=(
            "Asset ticker or name, e.g. 'BTC', 'TSLA', 'XAU', 'gold', 'S&P 500', or "
            "'BTC-USDT' to fix the quote currency. A full Atlas id checks that it "
            "exists."
        ),
    )
    exchange: ExchangeName | None = Field(
        default=None,
        description="Limit to one venue; all three when left out.",
    )
    include_dated_futures: bool = Field(
        default=False,
        description="Also list dated (expiring) futures, e.g. Binance quarterlies.",
    )
    limit: int = Field(
        default=20,
        ge=1,
        le=MAX_SEARCH_RESULTS,
        description=f"Most matches to return (1-{MAX_SEARCH_RESULTS}).",
    )


class AperiodicSymbolSearchTool(AperiodicBaseTool):
    """Find the Atlas symbol ids of an asset's perpetual contracts on each venue.

    With an API key it searches the symbol list Aperiodic serves for each venue;
    without one it searches the public coverage listing, which holds nearly all of
    the same contracts. Lists are cached for ``cache_seconds``.
    """

    name: str = "aperiodic_symbol_search"
    description: str = (
        "Find Aperiodic symbol ids for an asset across perpetual futures on "
        "binance-futures, okx-perps and hyperliquid-perps: crypto, tokenized stocks "
        "(TSLA, NVDA, AAPL), indices (SPX, US500) and commodities (XAU, GOLD, WTI), "
        "delisted contracts included. Search by ticker or common name. Returns "
        "exchange, symbol id and first_day/last_day, the first and last UTC day "
        "Aperiodic has data for the contract (a last_day in the past means it "
        "stopped trading). Call this before the other Aperiodic tools when unsure of "
        "a symbol id or its dates."
    )
    args_schema: type[BaseModel] = AperiodicSymbolSearchToolSchema
    cache_seconds: float = Field(
        default=3600.0,
        description="How long symbol lists are reused before being fetched again.",
    )

    _symbol_cache: dict[str, tuple[float, list[str]]] = PrivateAttr(
        default_factory=dict
    )
    _coverage_cache: tuple[float, Coverage] | None = PrivateAttr(default=None)

    def _fresh(self, fetched_at: float) -> bool:
        return time.monotonic() - fetched_at < self.cache_seconds

    async def _symbols(self, exchange: str, api_key: str) -> list[str]:
        cached = self._symbol_cache.get(exchange)
        if cached and self._fresh(cached[0]):
            return cached[1]
        symbols = await fetch_symbols(exchange, api_key)
        self._symbol_cache[exchange] = (time.monotonic(), symbols)
        return symbols

    async def _coverage(self, *, required: bool) -> Coverage:
        cached = self._coverage_cache
        if cached and self._fresh(cached[0]):
            return cached[1]
        try:
            coverage = await fetch_coverage()
        except AperiodicToolError:
            if required:
                raise
            return {}
        self._coverage_cache = (time.monotonic(), coverage)
        return coverage

    async def _search(
        self,
        query: str,
        exchange: str | None,
        include_dated_futures: bool,
        limit: int,
    ) -> str:
        try:
            api_key, preview = self._access()
            venues: list[str] = [exchange] if exchange else list(EXCHANGES)
            if api_key and not preview:
                coverage, lists = await asyncio.gather(
                    self._coverage(required=False),
                    asyncio.gather(
                        *(self._symbols(venue, api_key) for venue in venues)
                    ),
                )
                symbols = dict(zip(venues, lists, strict=True))
            else:
                coverage = await self._coverage(required=True)
                symbols = {venue: list(coverage.get(venue, {})) for venue in venues}
        except AperiodicToolError as error:
            return str(error)

        matches = find_matches(
            query, symbols, coverage, include_dated_futures=include_dated_futures
        )
        result: dict[str, Any] = {"query": query}
        if preview:
            result["symbol_list"] = (
                "public coverage listing (no API key set); it may miss a few "
                "contracts the full symbol list has"
            )
        result["matches"] = [
            {
                key: value
                for key, value in (
                    ("exchange", match.exchange),
                    ("symbol", match.symbol),
                    ("first_day", match.first_day),
                    ("last_day", match.last_day),
                )
                if value is not None
            }
            for match in matches[:limit]
        ]
        result["total"] = len(matches)
        if not matches:
            result["note"] = (
                "No symbol matched. Search by ticker without the quote currency "
                "(BTC, ETH, TSLA, XAU, GOLD). Hyperliquid HIP-3 markets carry a dex "
                "prefix, e.g. XYZ:TSLA."
            )
        elif len(matches) > limit:
            result["note"] = (
                f"Showing the best {limit} of {len(matches)}. Narrow by exchange or "
                "quote currency (e.g. 'BTC-USDT'), or raise limit."
            )
        return json.dumps(result, ensure_ascii=False, separators=(",", ":"))

    def _run(
        self,
        query: str,
        exchange: str | None = None,
        include_dated_futures: bool = False,
        limit: int = 20,
    ) -> str:
        return run_sync(self._search(query, exchange, include_dated_futures, limit))

    async def _arun(
        self,
        query: str,
        exchange: str | None = None,
        include_dated_futures: bool = False,
        limit: int = 20,
    ) -> str:
        return await self._search(query, exchange, include_dated_futures, limit)

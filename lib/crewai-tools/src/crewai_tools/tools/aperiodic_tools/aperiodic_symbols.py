"""Match a model's free-text asset query against Atlas symbol ids."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import re


QUOTE_CURRENCIES = ("USDT0", "USDT", "USDC", "USDH", "USDE", "BUSD", "USD")

PERP_WORDS = frozenset({"PERP", "PERPS", "PERPETUAL", "PERPETUALS"})

# A few names a model is likely to use for markets whose tickers differ by venue.
ALIASES: dict[str, tuple[str, ...]] = {
    "GOLD": ("GOLD", "XAU", "XAUT", "PAXG"),
    "SILVER": ("SILVER", "XAG"),
    "OIL": ("OIL", "WTI", "BRENT"),
    "CRUDE": ("OIL", "WTI", "BRENT"),
    "CRUDEOIL": ("OIL", "WTI", "BRENT"),
    "SP500": ("SPX", "SP500", "US500", "USA500"),
    "SNP500": ("SPX", "SP500", "US500", "USA500"),
    "SPX": ("SPX", "SP500", "US500", "USA500"),
    "US500": ("SPX", "SP500", "US500", "USA500"),
    "NASDAQ": ("USTECH", "USA100", "US100", "NDX", "NAS100"),
    "NASDAQ100": ("USTECH", "USA100", "US100", "NDX", "NAS100"),
    "NDX": ("USTECH", "USA100", "US100", "NDX", "NAS100"),
}


@dataclass(frozen=True)
class AtlasSymbol:
    """The parts of an Atlas id such as ``perpetual-XYZ:TSLA-USDC:USDC``."""

    symbol: str
    kind: str
    dex: str | None
    asset: str
    quote: str
    settle: str


def parse_symbol(symbol: str) -> AtlasSymbol | None:
    kind, separator, rest = symbol.partition("-")
    parts = rest.split("-")
    if not separator or len(parts) < 2 or not parts[0]:
        return None
    dex, _, asset = parts[0].rpartition(":")
    quote, _, settle = parts[1].partition(":")
    return AtlasSymbol(symbol, kind, dex or None, asset.upper(), quote, settle)


@dataclass(frozen=True)
class Query:
    assets: tuple[str, ...]
    quote: str | None = None
    dex: str | None = None
    exact: str | None = None


def parse_query(text: str) -> Query:
    """Read ``"TSLA"``, ``"btc-usdt"``, ``"BTCUSDT"``, ``"XYZ:TSLA"`` or a full id."""
    raw = text.strip()
    if raw.lower().startswith(("perpetual-", "future-")):
        return Query(assets=(), exact=raw)

    tokens = [token for token in re.split(r"[\s/_\-]+", raw.upper()) if token]
    if len(tokens) > 1:
        tokens = [token for token in tokens if token not in PERP_WORDS] or tokens
    if not tokens:
        return Query(assets=())
    alias = ALIASES.get(re.sub(r"[^A-Z0-9]", "", "".join(tokens).replace("&", "N")))
    if alias:
        return Query(assets=alias)

    head = tokens[0]
    quote = tokens[1] if len(tokens) > 1 else None
    dex, _, asset = head.rpartition(":")
    return Query(assets=(asset,), quote=quote, dex=dex or None)


def strip_quote(asset: str) -> tuple[str, str] | None:
    """``"BTCUSDT"`` -> ``("BTC", "USDT")``; None when no quote currency ends it."""
    for quote in QUOTE_CURRENCIES:
        if asset.endswith(quote) and len(asset) > len(quote):
            return asset[: -len(quote)], quote
    return None


def _rank(candidate: AtlasSymbol, query: Query) -> int | None:
    if query.quote and query.quote not in (candidate.quote, candidate.settle):
        return None
    if query.dex and candidate.dex != query.dex:
        return None
    best: int | None = None
    asset = candidate.asset
    unscaled = re.sub(r"^\d+", "", asset)
    for wanted in query.assets:
        if asset == wanted:
            rank = 0
        elif unscaled == wanted:
            rank = 1
        elif len(wanted) >= 3 and asset.startswith(wanted):
            rank = 2
        elif len(wanted) >= 3 and wanted in asset:
            rank = 3
        else:
            continue
        best = rank if best is None else min(best, rank)
    return best


MAIN_QUOTES = frozenset({"USDT", "USDC"})


@dataclass(frozen=True)
class Match:
    exchange: str
    symbol: str
    rank: int
    first_day: str | None
    last_day: str | None
    main_contract: bool = True
    """A USDT- or USDC-quoted perpetual, listed ahead of other quotes and expiries."""


def find_matches(
    query_text: str,
    symbols: Mapping[str, Iterable[str]],
    coverage: Mapping[str, Mapping[str, tuple[str, str]]],
    *,
    include_dated_futures: bool = False,
) -> list[Match]:
    """Symbols matching the query, best first, contracts still trading first."""
    query = parse_query(query_text)
    matches = _collect(query, symbols, coverage, include_dated_futures)
    if not matches and not query.exact and query.assets and not query.quote:
        split = strip_quote(query.assets[0])
        if split:
            retry = Query(assets=(split[0],), quote=split[1], dex=query.dex)
            matches = _collect(retry, symbols, coverage, include_dated_futures)
    newest = max((match.last_day or "" for match in matches), default="")
    return sorted(
        matches,
        key=lambda match: (
            match.rank,
            (match.last_day or "") < newest,
            not match.main_contract,
            match.exchange,
            match.symbol,
        ),
    )


def _collect(
    query: Query,
    symbols: Mapping[str, Iterable[str]],
    coverage: Mapping[str, Mapping[str, tuple[str, str]]],
    include_dated_futures: bool,
) -> list[Match]:
    matches: list[Match] = []
    for exchange, listed in symbols.items():
        days_by_symbol = coverage.get(exchange, {})
        for symbol in listed:
            parsed = parse_symbol(symbol)
            if query.exact is not None:
                rank: int | None = 0 if symbol.lower() == query.exact.lower() else None
            elif parsed is None:
                continue
            elif parsed.kind != "perpetual" and not include_dated_futures:
                continue
            else:
                rank = _rank(parsed, query)
            if rank is None:
                continue
            first_day, last_day = days_by_symbol.get(symbol, (None, None))
            main_contract = (
                parsed is not None
                and parsed.kind == "perpetual"
                and parsed.quote in MAIN_QUOTES
            )
            matches.append(
                Match(exchange, symbol, rank, first_day, last_day, main_contract)
            )
    return matches

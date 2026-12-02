"""Shared pieces of the Aperiodic tools: access, the SDK calls and result summaries.

Each Aperiodic data tool fetches one dataset through the ``aperiodic`` SDK and
answers with a compact JSON summary (row count, first and last interval,
statistics and the last few rows), never the full series, so a result fits in a
model's context.
"""

import asyncio
from collections.abc import Coroutine, Sequence
import concurrent.futures
from datetime import date, datetime
import json
import math
import os
import re
from typing import Any, ClassVar, Literal, TypeVar

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self


try:
    import aperiodic  # type: ignore[import-untyped,import-not-found,unused-ignore]
    import httpx
    import pandas as pd

    APERIODIC_AVAILABLE = True
except ImportError:
    APERIODIC_AVAILABLE = False

API_KEY_ENV = "APERIODIC_API_KEY"
PRICING_URL = "https://aperiodic.io/pricing"
PREVIEW_URL = "https://aperiodic.io/catalog#preview"

NO_KEY_MESSAGE = (
    f"No Aperiodic API key: set {API_KEY_ENV}, pass api_key=, or run "
    "aperiodic.login() once on this machine. A free account key covers a fixed "
    f"sample of markets and dates; see {PRICING_URL}."
)

PREVIEW_NOTE = (
    "No Aperiodic API key is set, so this used the public preview, which serves "
    f"only a small fixed sample (listed at {PREVIEW_URL}). Set {API_KEY_ENV} for "
    "more: a free account key covers a fixed sample of markets and dates; see "
    f"{PRICING_URL}."
)

ExchangeName = Literal["binance-futures", "okx-perps", "hyperliquid-perps"]
IntervalName = Literal["15s", "30s", "1m", "5m", "15m", "30m", "1h", "4h", "1d"]
TimestampName = Literal["exchange", "true"]
DerivativeMetricName = Literal["funding", "open_interest", "basis", "derivative_price"]
MetricName = Literal[
    "flow",
    "trade_size",
    "impact",
    "slippage",
    "vtwap",
    "range",
    "returns",
    "updownticks",
    "run_structure",
    "l1_price",
    "l1_imbalance",
    "l1_liquidity",
    "l2_imbalance",
    "l2_liquidity",
]
Dataset = Literal["ohlcv", "derivatives", "metrics"]

EXCHANGES: tuple[ExchangeName, ...] = (
    "binance-futures",
    "okx-perps",
    "hyperliquid-perps",
)

MAX_SEARCH_RESULTS = 50
MAX_LAST_ROWS = 50
DEFAULT_LAST_ROWS = 10
MAX_SUMMARY_COLUMNS = 8
SIGNIFICANT_DIGITS = 7
TIME_COLUMN = "time"

SYMBOL_HELP = (
    "Symbols are Atlas ids: perpetual-BTC-USDT:USDT (binance-futures, okx-perps), "
    "perpetual-BTC-USDC:USDC (hyperliquid-perps), perpetual-XYZ:TSLA-USDC:USDC (a "
    "Hyperliquid HIP-3 market; XYZ is its dex). If unsure of a symbol or its dates, "
    "call aperiodic_symbol_search first."
)

RANGE_HELP = (
    "Exchanges: binance-futures, okx-perps, hyperliquid-perps. Dates are UTC days, "
    "end_date inclusive; result times are UTC interval starts. Use a coarse interval "
    "(1h, 4h, 1d) for long ranges."
)

SUMMARY_HELP = (
    "Returns a compact JSON summary, not the full series: row count, first/last "
    "time, per-column first/last/min/max/mean and the last_n rows. Refusals (plan "
    "or preview limits) come back as an error message."
)

NO_ROWS_NOTE = (
    "No rows. The symbol may not exist on this exchange, or it has no data for "
    "these dates (not yet listed, or delisted). Check the id and its first and "
    "last day with aperiodic_symbol_search."
)

T = TypeVar("T")


class AperiodicToolError(Exception):
    """A failure worded for the model, returned as the tool's output."""


def ensure_sdk() -> None:
    """Raise a readable error when the optional dependencies are missing."""
    if not APERIODIC_AVAILABLE:
        raise ImportError(
            "The 'aperiodic' package (Python 3.11 or later) is required to use the "
            "Aperiodic tools. Install it with: uv add 'aperiodic[pandas]'"
        )


def resolve_access(
    api_key: str | None, preview: bool | None
) -> tuple[str | None, bool]:
    """The key to send and whether to use the public preview endpoint.

    ``preview=True`` always uses the preview (and its shared demo key).
    ``preview=None`` uses a key when one is found (passed in, ``APERIODIC_API_KEY``
    or the one ``aperiodic.login()`` saved) and falls back to the preview.
    ``preview=False`` requires a key.
    """
    if preview:
        return None, True
    key = api_key or aperiodic.default_api_key()
    if key:
        return key, False
    if preview is False:
        raise AperiodicToolError(NO_KEY_MESSAGE)
    return None, True


def run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Run ``coro`` to completion from synchronous code.

    Inside a running event loop the coroutine runs on its own loop in a worker
    thread, so nothing has to patch the caller's loop.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def describe_error(error: Exception, *, preview: bool) -> str:
    """A refusal or failure, worded so a model can correct its next call."""
    if isinstance(error, aperiodic.APIError):
        status = error.status_code
        text = f"Aperiodic API error {status}: {error.message}"
        details = [str(detail) for detail in (error.details or []) if detail]
        if details:
            text += f" ({'; '.join(details)})"
        if preview:
            return f"{text}. {PREVIEW_NOTE}"
        if status == 401:
            return f"{text}. The API key was rejected; check {API_KEY_ENV}."
        if status == 403:
            return f"{text}. See {PRICING_URL} for what each plan covers."
        if status == 429:
            return f"{text}. Rate limited: wait before retrying."
        return text
    if isinstance(error, aperiodic.DownloadError):
        return f"Downloading a data file from Aperiodic failed ({error}). Retry later."
    if isinstance(error, httpx.HTTPError):
        return (
            f"Could not reach Aperiodic ({type(error).__name__}: {error}). Retry later."
        )
    return str(error)


def _handled_errors() -> tuple[type[Exception], ...]:
    return (
        aperiodic.APIError,
        aperiodic.DownloadError,
        aperiodic.AperiodicDataError,
        httpx.HTTPError,
    )


async def fetch_frame(
    dataset: Dataset,
    *,
    metric: str | None,
    exchange: str,
    symbol: str,
    interval: str,
    timestamp: str,
    start_date: date,
    end_date: date,
    api_key: str | None,
    preview: bool,
) -> Any:
    """One dataset for one symbol and date range, as a pandas DataFrame."""
    params: dict[str, Any] = {
        "api_key": api_key,
        "exchange": exchange,
        "symbol": symbol,
        "interval": interval,
        "timestamp": timestamp,
        "start_date": start_date,
        "end_date": end_date,
        "output": "pandas",
        "show_progress": False,
        "preview": preview,
    }
    try:
        if dataset == "ohlcv":
            return await aperiodic.get_ohlcv_async(**params)
        if dataset == "derivatives":
            return await aperiodic.get_derivative_metrics_async(metric=metric, **params)
        return await aperiodic.get_metrics_async(metric=metric, **params)
    except _handled_errors() as error:
        raise AperiodicToolError(describe_error(error, preview=preview)) from error


async def fetch_symbols(exchange: str, api_key: str) -> list[str]:
    """Every symbol id Aperiodic lists for ``exchange``, delisted ones included."""
    try:
        symbols = await aperiodic.get_symbols_async(api_key=api_key, exchange=exchange)
    except _handled_errors() as error:
        raise AperiodicToolError(describe_error(error, preview=False)) from error
    return list(symbols)


Coverage = dict[str, dict[str, tuple[str, str]]]
"""exchange -> symbol id -> (first day, last day)."""


async def fetch_coverage() -> Coverage:
    """First and last day Aperiodic holds data for each contract (public, no key).

    Read from the raw data coverage listing: per dataset, venue and symbol, the
    first and last day captured. The days are merged across datasets.
    """
    try:
        listing = await aperiodic.get_raw_coverage_async()
    except _handled_errors() as error:
        raise AperiodicToolError(describe_error(error, preview=False)) from error
    return parse_coverage(listing)


def parse_coverage(listing: Any) -> Coverage:
    coverage: Coverage = {}
    if not isinstance(listing, dict):
        return coverage
    datasets = listing.get("coverage", {}).get("datasets", {})
    if not isinstance(datasets, dict):
        return coverage
    for venues in datasets.values():
        if not isinstance(venues, dict):
            continue
        for exchange, symbols in venues.items():
            if not isinstance(symbols, dict):
                continue
            merged = coverage.setdefault(exchange, {})
            for symbol, days in symbols.items():
                first, last = _days(days)
                if not first or not last:
                    continue
                known = merged.get(symbol)
                if known:
                    first, last = min(first, known[0]), max(last, known[1])
                merged[symbol] = (first, last)
    return coverage


def _days(days: Any) -> tuple[str | None, str | None]:
    if not isinstance(days, dict):
        return None, None
    first, last = days.get("first"), days.get("last")
    return (
        first if isinstance(first, str) else None,
        last if isinstance(last, str) else None,
    )


def compact_value(value: Any) -> Any:
    """A JSON-safe value with floats cut to a few significant digits."""
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp | datetime):
        return format_time(value)
    if hasattr(value, "item") and not isinstance(value, str | bytes):
        value = value.item()
    if isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return float(f"{value:.{SIGNIFICANT_DIGITS}g}")
    return str(value)


def format_time(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    stamp = pd.Timestamp(value)
    if stamp.second or stamp.microsecond:
        return str(stamp.strftime("%Y-%m-%d %H:%M:%S"))
    return str(stamp.strftime("%Y-%m-%d %H:%M"))


def _first_valid(series: Any) -> Any:
    index = series.first_valid_index()
    return None if index is None else series.loc[index]


def _last_valid(series: Any) -> Any:
    index = series.last_valid_index()
    return None if index is None else series.loc[index]


def _column_stats(series: Any) -> dict[str, Any]:
    if series.isna().all():
        return {"first": None, "last": None, "min": None, "max": None, "mean": None}
    return {
        "first": compact_value(_first_valid(series)),
        "last": compact_value(_last_valid(series)),
        "min": compact_value(series.min()),
        "max": compact_value(series.max()),
        "mean": compact_value(series.mean()),
    }


def _ohlcv_period(frame: Any) -> dict[str, Any]:
    """The whole range as one bar, plus its change."""
    period: dict[str, Any] = {}
    if "open" in frame:
        period["open"] = compact_value(_first_valid(frame["open"]))
    if "high" in frame:
        period["high"] = compact_value(frame["high"].max())
    if "low" in frame:
        period["low"] = compact_value(frame["low"].min())
    if "close" in frame:
        period["close"] = compact_value(_last_valid(frame["close"]))
    opened, closed = period.get("open"), period.get("close")
    if isinstance(opened, int | float) and isinstance(closed, int | float) and opened:
        period["change_pct"] = compact_value((closed / opened - 1) * 100)
    for column in ("volume", "volume_notional"):
        if column in frame:
            period[column] = compact_value(frame[column].sum())
    return period


def select_columns(
    available: Sequence[str], requested: Sequence[str] | None
) -> list[str]:
    """The columns to summarize: the requested ones, else the first few."""
    if not requested:
        return list(available[:MAX_SUMMARY_COLUMNS])
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise AperiodicToolError(
            f"Unknown column(s): {', '.join(unknown)}. "
            f"This dataset has: {', '.join(available)}."
        )
    return list(dict.fromkeys(requested))


def summarize_frame(
    frame: Any,
    *,
    request: dict[str, Any],
    last_n: int = DEFAULT_LAST_ROWS,
    columns: Sequence[str] | None = None,
    ohlcv: bool = False,
) -> dict[str, Any]:
    """Describe ``frame`` in a few hundred tokens, whatever its length.

    The result repeats ``request``, then gives the row count, the first and last
    interval, per-column statistics (or, for OHLCV, the range as one bar) and the
    last ``last_n`` rows (at most ``MAX_LAST_ROWS``).
    """
    summary: dict[str, Any] = dict(request)
    if frame.empty:
        summary["rows"] = 0
        summary["note"] = NO_ROWS_NOTE
        return summary

    value_columns = [name for name in frame.columns if name != TIME_COLUMN]
    selected = select_columns(value_columns, columns)
    has_time = TIME_COLUMN in frame.columns

    summary["rows"] = len(frame)
    if has_time:
        summary["first_time"] = format_time(frame[TIME_COLUMN].iloc[0])
        summary["last_time"] = format_time(frame[TIME_COLUMN].iloc[-1])
        summary["time_zone"] = "UTC, start of each interval"

    if len(selected) < len(value_columns):
        summary["all_columns"] = value_columns
        summary["columns_note"] = (
            f"Summarizing {len(selected)} of {len(value_columns)} columns; "
            "pass columns=[...] to choose others."
        )

    if ohlcv:
        summary["period"] = _ohlcv_period(frame)
    else:
        summary["stats"] = {
            name: _column_stats(frame[name])
            for name in selected
            if pd.api.types.is_numeric_dtype(frame[name])
        }

    shown = max(0, min(last_n, MAX_LAST_ROWS))
    if shown:
        tail = frame.tail(shown)
        header = ([TIME_COLUMN] if has_time else []) + selected
        summary["last_rows"] = {
            "columns": header,
            "rows": [
                [compact_value(value) for value in row]
                for row in tail[header].itertuples(index=False, name=None)
            ],
        }
        if shown < len(frame):
            summary["rows_note"] = f"Showing the last {shown} of {len(frame)} rows."
    return summary


_INTERVAL_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def estimate_bars(start_date: date, end_date: date, interval: str) -> int:
    """Upper bound on the rows a request returns."""
    match = re.fullmatch(r"(\d+)([smhd])", interval)
    if not match:
        return 0
    seconds = int(match.group(1)) * _INTERVAL_SECONDS[match.group(2)]
    days = (end_date - start_date).days + 1
    return days * 86400 // seconds


class AperiodicRangeInput(BaseModel):
    """Arguments shared by the Aperiodic data tools."""

    exchange: ExchangeName = Field(
        ..., description="Venue: binance-futures, okx-perps or hyperliquid-perps."
    )
    symbol: str = Field(
        ...,
        description=(
            "Atlas symbol id, e.g. perpetual-BTC-USDT:USDT (Binance, OKX), "
            "perpetual-BTC-USDC:USDC (Hyperliquid) or perpetual-XYZ:TSLA-USDC:USDC "
            "(Hyperliquid HIP-3). Find it with aperiodic_symbol_search."
        ),
    )
    start_date: date = Field(..., description="First UTC day, YYYY-MM-DD.")
    end_date: date = Field(..., description="Last UTC day, YYYY-MM-DD (inclusive).")
    interval: IntervalName = Field(
        default="1h",
        description="Bar length. 15s and 30s are not available on every plan.",
    )
    timestamp: TimestampName = Field(
        default="exchange",
        description=(
            "'exchange': times reported by the venue. 'true': when the data reached "
            "Aperiodic's servers."
        ),
    )
    last_n: int = Field(
        default=DEFAULT_LAST_ROWS,
        ge=0,
        le=MAX_LAST_ROWS,
        description=f"How many of the latest rows to include (0-{MAX_LAST_ROWS}).",
    )

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        if self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date")
        return self


class AperiodicBaseTool(BaseTool):
    """Shared settings of the Aperiodic tools: the API key and preview mode.

    Without a key the tools use Aperiodic's public preview, which serves only a
    small fixed sample. Errors from the API (an unknown symbol format, a request
    outside the key's plan, a preview refusal) are returned to the agent as the
    tool's output, so it can correct its next call.
    """

    api_key: str | None = Field(
        default_factory=lambda: os.getenv(API_KEY_ENV),
        description=(
            "Aperiodic API key. If not provided, it is read from the environment "
            "variable APERIODIC_API_KEY; a key saved by aperiodic.login() is used "
            "when neither is set."
        ),
    )
    preview: bool | None = Field(
        default=None,
        description=(
            "None: use the key when one is found, else the public preview. "
            "True: always use the public preview. False: require a key."
        ),
    )
    package_dependencies: list[str] = Field(
        default_factory=lambda: ["aperiodic", "pandas"]
    )
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name=API_KEY_ENV,
                description=(
                    "API key for Aperiodic market data (optional: without it the "
                    "tools use a small public preview)"
                ),
                required=False,
            ),
        ]
    )

    def __init__(self, **kwargs: Any):
        ensure_sdk()
        super().__init__(**kwargs)

    def _access(self) -> tuple[str | None, bool]:
        return resolve_access(self.api_key, self.preview)


class AperiodicDataTool(AperiodicBaseTool):
    """A tool that fetches one dataset and answers with its summary."""

    dataset: ClassVar[Dataset]
    max_bars: int = Field(
        default=250_000,
        description=(
            "Refuse requests that would return more rows than this (days times "
            "bars per day), so one call cannot download months of 1-minute data."
        ),
    )

    async def _summarize(
        self,
        *,
        metric: str | None,
        exchange: str,
        symbol: str,
        start_date: date,
        end_date: date,
        interval: str,
        timestamp: str,
        last_n: int,
        columns: list[str] | None = None,
    ) -> str:
        try:
            bars = estimate_bars(start_date, end_date, interval)
            if bars > self.max_bars:
                raise AperiodicToolError(
                    f"This request spans about {bars:,} {interval} intervals, more "
                    f"than this tool's limit of {self.max_bars:,}. Use a coarser "
                    "interval or a shorter date range."
                )
            api_key, preview = self._access()
            frame = await fetch_frame(
                self.dataset,
                metric=metric,
                exchange=exchange,
                symbol=symbol,
                interval=interval,
                timestamp=timestamp,
                start_date=start_date,
                end_date=end_date,
                api_key=api_key,
                preview=preview,
            )
            request: dict[str, Any] = {
                "exchange": exchange,
                "symbol": symbol,
                "dataset": metric or self.dataset,
                "interval": interval,
                "timestamp": timestamp,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
            }
            if preview:
                request["access"] = "public preview (no API key)"
            summary = summarize_frame(
                frame,
                request=request,
                last_n=last_n,
                columns=columns,
                ohlcv=self.dataset == "ohlcv",
            )
        except AperiodicToolError as error:
            return str(error)
        return json.dumps(summary, ensure_ascii=False, separators=(",", ":"))

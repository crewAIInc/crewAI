import json
from typing import Any
from unittest.mock import AsyncMock

import pytest


aperiodic = pytest.importorskip("aperiodic")
pd = pytest.importorskip("pandas")

from crewai_tools import (  # noqa: E402
    AperiodicDerivativesTool,
    AperiodicMetricsTool,
    AperiodicOHLCVTool,
    AperiodicSymbolSearchTool,
)
from crewai_tools.tools.aperiodic_tools import aperiodic_base  # noqa: E402


RANGE = {
    "exchange": "binance-futures",
    "symbol": "perpetual-BTC-USDT:USDT",
    "start_date": "2025-05-01",
    "end_date": "2025-05-02",
    "interval": "1h",
}

COVERAGE = {
    "coverage": {
        "datasets": {
            "ohlcv": {
                "binance-futures": {
                    "perpetual-TSLA-USDT:USDT": {
                        "first": "2026-02-01",
                        "last": "2026-11-30",
                    },
                    "perpetual-BTC-USDT:USDT": {
                        "first": "2020-01-01",
                        "last": "2026-11-30",
                    },
                },
                "hyperliquid-perps": {
                    "perpetual-XYZ:TSLA-USDC:USDC": {
                        "first": "2026-03-01",
                        "last": "2026-11-30",
                    },
                },
            }
        }
    }
}


def _frame(**columns: list[float]) -> Any:
    rows = len(next(iter(columns.values())))
    return pd.DataFrame(
        {"time": pd.date_range("2025-05-01", periods=rows, freq="h"), **columns}
    )


@pytest.fixture(autouse=True)
def no_ambient_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APERIODIC_API_KEY", raising=False)
    monkeypatch.setattr(aperiodic, "default_api_key", lambda: None)


def test_tool_names_match_the_langchain_package() -> None:
    names = {
        tool.name
        for tool in (
            AperiodicSymbolSearchTool(),
            AperiodicOHLCVTool(),
            AperiodicDerivativesTool(),
            AperiodicMetricsTool(),
        )
    }
    assert names == {
        "aperiodic_symbol_search",
        "aperiodic_ohlcv",
        "aperiodic_derivatives",
        "aperiodic_metrics",
    }


def test_ohlcv_summarizes_the_range_as_one_bar(monkeypatch: pytest.MonkeyPatch) -> None:
    fetch = AsyncMock(
        return_value=_frame(
            open=[100.0, 110.0, 120.0],
            high=[111.0, 121.0, 130.0],
            low=[99.0, 109.0, 119.0],
            close=[110.0, 120.0, 125.0],
            volume=[1.0, 2.0, 3.0],
        )
    )
    monkeypatch.setattr(aperiodic, "get_ohlcv_async", fetch)

    result = json.loads(AperiodicOHLCVTool(api_key="k").run(**RANGE, last_n=2))

    assert result["rows"] == 3
    assert result["period"] == {
        "open": 100.0,
        "high": 130.0,
        "low": 99.0,
        "close": 125.0,
        "change_pct": 25.0,
        "volume": 6.0,
    }
    assert len(result["last_rows"]["rows"]) == 2
    assert result["rows_note"] == "Showing the last 2 of 3 rows."
    kwargs = fetch.call_args.kwargs
    assert kwargs["api_key"] == "k"
    assert kwargs["preview"] is False
    assert kwargs["output"] == "pandas"


def test_derivatives_pass_the_metric_and_pick_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fetch = AsyncMock(return_value=_frame(funding_rate=[0.1, 0.3], other=[1.0, 2.0]))
    monkeypatch.setattr(aperiodic, "get_derivative_metrics_async", fetch)

    result = json.loads(
        AperiodicDerivativesTool(api_key="k").run(
            metric="funding", columns=["funding_rate"], **RANGE
        )
    )

    assert fetch.call_args.kwargs["metric"] == "funding"
    assert list(result["stats"]) == ["funding_rate"]
    assert result["stats"]["funding_rate"]["max"] == 0.3
    assert result["dataset"] == "funding"


def test_metrics_default_to_the_first_eight_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    columns = {f"c{i}": [float(i), float(i) + 1] for i in range(10)}
    monkeypatch.setattr(
        aperiodic, "get_metrics_async", AsyncMock(return_value=_frame(**columns))
    )

    result = json.loads(
        AperiodicMetricsTool(api_key="k").run(metric="l1_liquidity", **RANGE)
    )

    assert len(result["stats"]) == 8
    assert result["all_columns"] == [f"c{i}" for i in range(10)]


def test_unknown_column_is_reported_to_the_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        aperiodic, "get_metrics_async", AsyncMock(return_value=_frame(a=[1.0]))
    )

    result = AperiodicMetricsTool(api_key="k").run(
        metric="flow", columns=["nope"], **RANGE
    )

    assert result == "Unknown column(s): nope. This dataset has: a."


def test_api_refusal_comes_back_as_text(monkeypatch: pytest.MonkeyPatch) -> None:
    error = aperiodic.APIError("plan does not include this symbol", 403)
    monkeypatch.setattr(aperiodic, "get_ohlcv_async", AsyncMock(side_effect=error))

    result = AperiodicOHLCVTool(api_key="k").run(**RANGE)

    assert result.startswith("Aperiodic API error 403: plan does not include")
    assert "https://aperiodic.io/pricing" in result


def test_without_a_key_the_public_preview_is_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fetch = AsyncMock(return_value=_frame(open=[1.0], close=[2.0]))
    monkeypatch.setattr(aperiodic, "get_ohlcv_async", fetch)

    result = json.loads(AperiodicOHLCVTool().run(**RANGE))

    assert fetch.call_args.kwargs["preview"] is True
    assert result["access"] == "public preview (no API key)"


def test_preview_false_requires_a_key() -> None:
    result = AperiodicOHLCVTool(preview=False).run(**RANGE)

    assert result.startswith("No Aperiodic API key")


def test_oversized_request_is_refused_before_any_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fetch = AsyncMock()
    monkeypatch.setattr(aperiodic, "get_ohlcv_async", fetch)

    result = AperiodicOHLCVTool(api_key="k", max_bars=100).run(
        **{**RANGE, "end_date": "2025-06-30", "interval": "1m"}
    )

    assert "more than this tool's limit of 100" in result
    fetch.assert_not_called()


def test_end_date_before_start_date_is_rejected() -> None:
    with pytest.raises(ValueError, match="end_date must be on or after start_date"):
        AperiodicOHLCVTool(api_key="k").run(
            **{**RANGE, "start_date": "2025-05-03", "end_date": "2025-05-01"}
        )


def test_symbol_search_without_a_key_uses_the_public_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        aperiodic, "get_raw_coverage_async", AsyncMock(return_value=COVERAGE)
    )

    result = json.loads(AperiodicSymbolSearchTool().run(query="TSLA"))

    assert result["total"] == 2
    assert {match["symbol"] for match in result["matches"]} == {
        "perpetual-TSLA-USDT:USDT",
        "perpetual-XYZ:TSLA-USDC:USDC",
    }
    assert result["matches"][0]["first_day"] in {"2026-02-01", "2026-03-01"}


def test_symbol_search_with_a_key_lists_each_venue_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listing = AsyncMock(
        side_effect=lambda api_key, exchange: {
            "binance-futures": ["perpetual-BTC-USDT:USDT"],
            "okx-perps": ["perpetual-BTC-USDT:USDT"],
            "hyperliquid-perps": ["perpetual-BTC-USDC:USDC"],
        }[exchange]
    )
    monkeypatch.setattr(aperiodic, "get_symbols_async", listing)
    monkeypatch.setattr(
        aperiodic, "get_raw_coverage_async", AsyncMock(return_value=COVERAGE)
    )
    tool = AperiodicSymbolSearchTool(api_key="k")

    first = json.loads(tool.run(query="btc"))
    tool.run(query="btc")

    assert first["total"] == 3
    assert listing.call_count == 3


def test_symbol_search_without_a_match_says_how_to_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        aperiodic, "get_raw_coverage_async", AsyncMock(return_value=COVERAGE)
    )

    result = json.loads(AperiodicSymbolSearchTool().run(query="ZZZZ"))

    assert result["matches"] == []
    assert "No symbol matched" in result["note"]


@pytest.mark.asyncio
async def test_arun_works_inside_a_running_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        aperiodic,
        "get_ohlcv_async",
        AsyncMock(return_value=_frame(open=[1.0], close=[2.0])),
    )

    result = json.loads(await AperiodicOHLCVTool(api_key="k").arun(**RANGE))

    assert result["period"]["change_pct"] == 100.0


def test_sync_run_inside_a_running_loop_does_not_nest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    monkeypatch.setattr(
        aperiodic,
        "get_ohlcv_async",
        AsyncMock(return_value=_frame(open=[1.0], close=[2.0])),
    )

    async def call() -> str:
        return AperiodicOHLCVTool(api_key="k").run(**RANGE)

    assert json.loads(asyncio.run(call()))["rows"] == 1


def test_missing_sdk_raises_a_readable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(aperiodic_base, "APERIODIC_AVAILABLE", False)

    with pytest.raises(ImportError, match="aperiodic"):
        AperiodicOHLCVTool()

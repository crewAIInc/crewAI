import json
import subprocess
import sys
from typing import Any

import httpx
import pytest

from crewai_tools.tools.brightdata_tool import brightdata_dataset
from crewai_tools.tools.brightdata_tool.brightdata_dataset import (
    BrightDataDatasetTool,
    BrightDataDatasetToolException,
)


API = "https://api.brightdata.com/datasets/v3"


class FakeBrightData:
    """Answers the three dataset endpoints and records the requests it gets."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.trigger = httpx.Response(200, json={"snapshot_id": "snap_1"})
        self.progress = [httpx.Response(200, json={"status": "ready"})]
        self.snapshot = httpx.Response(200, text='[{"title": "Widget"}]')

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path.endswith("/trigger"):
            return self.trigger
        if "/progress/" in request.url.path:
            return self.progress.pop(0)
        if "/snapshot/" in request.url.path:
            return self.snapshot
        return httpx.Response(200, text="redirect target")


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeBrightData:
    fake = FakeBrightData()
    real_client = httpx.AsyncClient

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setenv("BRIGHT_DATA_API_KEY", "test_api_key")
    monkeypatch.setattr(brightdata_dataset.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(fake), **kwargs),
    )
    return fake


async def _fetch(tool: BrightDataDatasetTool, **overrides: Any) -> str:
    arguments = {
        "dataset_type": "amazon_product",
        "output_format": "json",
        "url": "https://www.amazon.com/dp/B0TEST",
    }
    return await tool.get_dataset_data_async(**{**arguments, **overrides})


@pytest.mark.asyncio
async def test_async_fetch_triggers_polls_and_returns_the_snapshot(api):
    api.progress = [
        httpx.Response(200, json={"status": "running"}),
        httpx.Response(200, json={"status": "ready"}),
    ]

    result = await _fetch(
        BrightDataDatasetTool(), zipcode="94107", additional_params={"pages": 2}
    )

    assert result == '[{"title": "Widget"}]'
    trigger, first_poll, second_poll, snapshot = api.requests
    assert trigger.method == "POST"
    assert str(trigger.url) == (
        f"{API}/trigger?dataset_id=gd_l7q7dkf244hwjntr0&include_errors=true"
    )
    assert json.loads(trigger.content) == [
        {"url": "https://www.amazon.com/dp/B0TEST", "zipcode": "94107", "pages": 2}
    ]
    assert trigger.headers["Authorization"] == "Bearer test_api_key"
    assert str(first_poll.url) == str(second_poll.url) == f"{API}/progress/snap_1"
    assert str(snapshot.url) == f"{API}/snapshot/snap_1?format=json"


def test_run_returns_the_snapshot(api):
    tool = BrightDataDatasetTool(
        dataset_type="amazon_product", url="https://www.amazon.com/dp/B0TEST"
    )

    assert tool._run(format="csv") == '[{"title": "Widget"}]'
    assert api.requests[-1].url.params["format"] == "csv"


@pytest.mark.asyncio
async def test_async_fetch_follows_a_redirected_snapshot(api):
    api.snapshot = httpx.Response(
        302, headers={"Location": "https://storage.brightdata.com/snap_1.json"}
    )

    assert await _fetch(BrightDataDatasetTool()) == "redirect target"
    assert api.requests[-1].url.host == "storage.brightdata.com"
    assert "Authorization" not in api.requests[-1].headers


@pytest.mark.parametrize(
    ("failing", "message"),
    [
        ("trigger", r"Trigger failed: denied \(Error Code: 401\)"),
        ("progress", r"Status check failed: denied \(Error Code: 401\)"),
        ("snapshot", r"Result fetch failed: denied \(Error Code: 401\)"),
    ],
)
@pytest.mark.asyncio
async def test_async_fetch_reports_which_step_the_api_refused(api, failing, message):
    refused = httpx.Response(401, text="denied")
    if failing == "progress":
        api.progress = [refused]
    else:
        setattr(api, failing, refused)

    with pytest.raises(BrightDataDatasetToolException, match=message):
        await _fetch(BrightDataDatasetTool())


@pytest.mark.asyncio
async def test_async_fetch_raises_when_the_job_fails(api):
    api.progress = [httpx.Response(200, json={"status": "error", "reason": "blocked"})]

    with pytest.raises(
        BrightDataDatasetToolException,
        match=r"Job failed: \{'status': 'error', 'reason': 'blocked'\} \(Error Code: 0\)",
    ):
        await _fetch(BrightDataDatasetTool())


@pytest.mark.asyncio
async def test_async_fetch_times_out_when_the_job_never_finishes(api, monkeypatch):
    monkeypatch.setattr(brightdata_dataset, "timeout", 2)
    api.progress = [httpx.Response(200, json={"status": "running"})] * 2

    with pytest.raises(TimeoutError, match="Polling timed out before job completed"):
        await _fetch(BrightDataDatasetTool())


@pytest.mark.asyncio
async def test_async_fetch_rejects_an_unknown_dataset(api):
    with pytest.raises(ValueError, match="Unable to find the dataset for nope"):
        await _fetch(BrightDataDatasetTool(), dataset_type="nope")
    assert api.requests == []


def test_run_returns_api_refusals_as_text(api):
    api.trigger = httpx.Response(401, text="denied")
    tool = BrightDataDatasetTool(
        dataset_type="amazon_product", url="https://www.amazon.com/dp/B0TEST"
    )

    assert tool._run() == (
        "Exception occured in method : get_dataset_data_async. "
        "Details - Trigger failed: denied (Error Code: 401)"
    )


def test_run_returns_timeouts_as_text(api, monkeypatch):
    monkeypatch.setattr(brightdata_dataset, "timeout", 0)
    tool = BrightDataDatasetTool(
        dataset_type="amazon_product", url="https://www.amazon.com/dp/B0TEST"
    )

    assert tool._run() == (
        "Timeout Exception occured in method : get_dataset_data_async. "
        "Details - Polling timed out before job completed."
    )


def test_run_returns_connection_errors_as_text(api, monkeypatch):
    def refuse(self: FakeBrightData, request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(FakeBrightData, "__call__", refuse)
    tool = BrightDataDatasetTool(
        dataset_type="amazon_product", url="https://www.amazon.com/dp/B0TEST"
    )

    assert tool._run() == "Bright Data API error: connection refused"


def test_crewai_tools_imports_without_aiohttp():
    """aiohttp is not in the default install, so the import must not need it."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['aiohttp'] = None\n"
            "import crewai_tools\n"
            "print(crewai_tools.BrightDataDatasetTool.__name__)",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "BrightDataDatasetTool"

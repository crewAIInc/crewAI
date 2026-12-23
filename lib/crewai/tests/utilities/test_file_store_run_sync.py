import pytest

from crewai.utilities.file_store import _run_sync


@pytest.mark.asyncio
async def test_run_sync_preserves_runtime_error_from_coroutine() -> None:
    async def failing() -> None:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="^boom$"):
        _run_sync(failing())

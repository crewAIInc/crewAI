"""An async batch must not wait forever for a permit that cannot be released."""

import asyncio
from unittest.mock import patch

from crewai_files import FileBytes, ImageFile
from crewai_files.cache.cleanup import (
    acleanup_expired_files,
    acleanup_provider_files,
    acleanup_uploaded_files,
)
from crewai_files.cache.upload_cache import UploadCache
from crewai_files.processing.processor import FileProcessor
from crewai_files.resolution.resolver import FileResolver
import pytest


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, -1])
async def test_file_batches_reject_nonpositive_concurrency(limit: int) -> None:
    files = {"img": ImageFile(source=FileBytes(data=b"data", filename="test.png"))}
    with pytest.raises(ValueError, match="max_concurrency"):
        await asyncio.wait_for(
            FileProcessor().aprocess_files(files, max_concurrency=limit), timeout=1
        )
    with pytest.raises(ValueError, match="max_concurrency"):
        await asyncio.wait_for(
            FileResolver().aresolve_files(files, "openai", max_concurrency=limit),
            timeout=1,
        )


@pytest.mark.asyncio
async def test_cleanup_rejects_zero_concurrency_before_deleting() -> None:
    cache = UploadCache()
    await cache.aset_by_hash("hash", "text/plain", "openai", "file-1")
    with patch("crewai_files.cache.cleanup._uploader_or_none") as get_uploader:
        with pytest.raises(ValueError, match="max_concurrency"):
            await asyncio.wait_for(
                acleanup_uploaded_files(cache, max_concurrency=0), timeout=1
            )
        with pytest.raises(ValueError, match="max_concurrency"):
            await asyncio.wait_for(
                acleanup_provider_files("openai", cache=cache, max_concurrency=0),
                timeout=1,
            )
        with pytest.raises(ValueError, match="max_concurrency"):
            await acleanup_expired_files(
                cache, delete_from_provider=True, max_concurrency=0
            )
        get_uploader.assert_not_called()
    assert len(cache) == 1


@pytest.mark.asyncio
async def test_one_permit_still_processes_the_batch() -> None:
    files = {"img": ImageFile(source=FileBytes(data=b"data", filename="test.png"))}
    processed = await FileProcessor().aprocess_files(files, max_concurrency=1)
    assert processed == files

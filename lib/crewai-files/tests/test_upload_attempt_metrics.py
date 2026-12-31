"""Upload attempts report their own outcome even when the resolver handles errors."""

import asyncio
import logging
from unittest.mock import AsyncMock, Mock, patch

from crewai_files import FileBytes, ImageFile
from crewai_files.processing.exceptions import (
    PermanentUploadError,
    TransientUploadError,
)
from crewai_files.resolution.resolver import FileResolver
from crewai_files.uploaders import UploadResult
import pytest


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("error", "category"),
    [
        (PermanentUploadError("rejected"), "permanent"),
        (TransientUploadError("try again"), "transient"),
        (RuntimeError("unavailable"), "unknown"),
    ],
)
def test_failed_attempt_is_logged_as_failed(
    caplog: pytest.LogCaptureFixture,
    error: Exception,
    category: str,
    use_async: bool,
) -> None:
    file = ImageFile(source=FileBytes(data=b"data", filename="test.png"))
    uploaded = UploadResult(
        file_id="file-1", provider="openai", content_type="image/png"
    )
    uploader = Mock()
    caplog.set_level(logging.DEBUG, logger="crewai_files.cache.metrics")

    if use_async:
        uploader.aupload = AsyncMock(side_effect=[error, uploaded])
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = asyncio.run(
                FileResolver._aupload_with_retry(uploader, file, "openai", 4)
            )
    else:
        uploader.upload.side_effect = [error, uploaded]
        with patch("time.sleep"):
            result = FileResolver._upload_with_retry(uploader, file, "openai", 4)

    records = [
        vars(record)
        for record in caplog.records
        if record.name == "crewai_files.cache.metrics"
    ]
    assert records[0]["success"] is False
    assert records[0]["error_type"] == category
    assert "upload" in records[0]["message"] and "failed" in records[0]["message"]
    if category == "permanent":
        assert result is None
        assert len(records) == 1
    else:
        assert result is uploaded
        assert len(records) == 2
        assert records[1]["success"] is True
        assert records[1]["file_id"] == "file-1"

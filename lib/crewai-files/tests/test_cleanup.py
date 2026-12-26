"""Tests for uploaded file cleanup."""

import asyncio
from datetime import datetime, timedelta, timezone

import crewai_files.cache.cleanup as cleanup_module
from crewai_files.cache.cleanup import (
    acleanup_expired_files,
    acleanup_provider_files,
    acleanup_uploaded_files,
    cleanup_uploaded_files,
)
from crewai_files.cache.upload_cache import UploadCache
import pytest


class MockUploader:
    """Uploader with successful and failed deletions."""

    def delete(self, file_id: str) -> bool:
        return file_id != "failed"

    async def adelete(self, file_id: str) -> bool:
        return self.delete(file_id)


@pytest.fixture
def cache():
    cache = UploadCache()

    cache.set_by_hash("hash-1", "text/plain", "gemini", file_id="success")
    cache.set_by_hash("hash-2", "text/plain", "gemini", file_id="failed")
    cache.set_by_hash("hash-3", "text/plain", "anthropic", file_id="excluded")

    return cache


@pytest.mark.parametrize("asynchronous", [False, True])
def test_cleanup_preserves_failed_and_excluded_uploads(
    cache, monkeypatch, asynchronous
):
    """Only successfully deleted uploads should be removed."""
    monkeypatch.setattr(
        cleanup_module,
        "_uploader_or_none",
        lambda provider: MockUploader(),
    )

    if asynchronous:
        cleaned = asyncio.run(acleanup_uploaded_files(cache, providers=["gemini"]))
    else:
        cleaned = cleanup_uploaded_files(cache, providers=["gemini"])

    assert cleaned == 1
    assert len(cache) == 2
    assert {upload.file_id for upload in cache.get_all_for_provider("gemini")} == {
        "failed"
    }
    assert {upload.file_id for upload in cache.get_all_for_provider("anthropic")} == {
        "excluded"
    }


@pytest.mark.parametrize("asynchronous", [False, True])
def test_cleanup_preserves_uploads_without_uploader(cache, monkeypatch, asynchronous):
    """Uploads should remain cached when no uploader is available."""
    monkeypatch.setattr(
        cleanup_module,
        "_uploader_or_none",
        lambda provider: None,
    )

    if asynchronous:
        cleaned = asyncio.run(acleanup_uploaded_files(cache))
    else:
        cleaned = cleanup_uploaded_files(cache)

    assert cleaned == 0
    assert len(cache) == 3


@pytest.mark.parametrize("asynchronous", [False, True])
def test_cache_only_cleanup_respects_provider_filter(cache, asynchronous):
    """Cache-only cleanup should preserve excluded providers."""
    if asynchronous:
        asyncio.run(
            acleanup_uploaded_files(
                cache,
                delete_from_provider=False,
                providers=["gemini"],
            )
        )
    else:
        cleanup_uploaded_files(
            cache,
            delete_from_provider=False,
            providers=["gemini"],
        )

    assert len(cache) == 1
    assert not cache.get_all_for_provider("gemini")
    assert len(cache.get_all_for_provider("anthropic")) == 1


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("delete_from_provider", [False, True])
def test_cleanup_removes_expired_uploads(
    monkeypatch, asynchronous, delete_from_provider
):
    """Cleanup should remove expired entries as well as live uploads."""
    cache = UploadCache()

    cache.set_by_hash(
        "hash-live",
        "text/plain",
        "gemini",
        file_id="live",
    )
    cache.set_by_hash(
        "hash-expired",
        "text/plain",
        "gemini",
        file_id="expired",
        expires_at=datetime.now(timezone.utc) - timedelta(hours=1),
    )

    monkeypatch.setattr(
        cleanup_module,
        "_uploader_or_none",
        lambda provider: MockUploader(),
    )

    assert len(cache) == 2

    if asynchronous:
        asyncio.run(
            acleanup_uploaded_files(
                cache,
                delete_from_provider=delete_from_provider,
            )
        )
    else:
        cleanup_uploaded_files(
            cache,
            delete_from_provider=delete_from_provider,
        )

    assert len(cache) == 0


@pytest.mark.parametrize("max_concurrency", [0, -1])
def test_acleanup_uploaded_files_rejects_non_positive_concurrency(
    cache, max_concurrency
):
    """Semaphore(0) would hang cleanup forever; fail fast instead."""
    with pytest.raises(ValueError, match="max_concurrency must be at least 1"):
        asyncio.run(acleanup_uploaded_files(cache, max_concurrency=max_concurrency))


@pytest.mark.parametrize("max_concurrency", [0, -1])
def test_acleanup_expired_files_rejects_non_positive_concurrency(
    cache, max_concurrency
):
    with pytest.raises(ValueError, match="max_concurrency must be at least 1"):
        asyncio.run(acleanup_expired_files(cache, max_concurrency=max_concurrency))


@pytest.mark.parametrize("max_concurrency", [0, -1])
def test_acleanup_provider_files_rejects_non_positive_concurrency(
    max_concurrency,
):
    with pytest.raises(ValueError, match="max_concurrency must be at least 1"):
        asyncio.run(acleanup_provider_files("gemini", max_concurrency=max_concurrency))

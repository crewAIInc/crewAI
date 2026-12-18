"""In-memory upload expiry must survive the loop used by a synchronous write."""

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from crewai_files.cache.upload_cache import UploadCache


def test_sync_upload_expires_after_writer_loop_closes() -> None:
    cache = UploadCache(ttl=60)
    upload = cache.set_by_hash("one", "text/plain", "openai", "file-1")
    assert cache.get_by_hash("one", "openai") == upload

    with patch("crewai_files.cache.upload_cache.datetime") as clock:
        clock.now.return_value = upload.uploaded_at + timedelta(seconds=61)
        assert cache.get_by_hash("one", "openai") is None
        assert len(cache) == 0


def test_listing_and_cleanup_honor_cache_ttl_without_provider_expiry() -> None:
    cache = UploadCache(ttl=60)
    upload = cache.set_by_hash("one", "text/plain", "openai", "file-1")
    future = datetime.now(timezone.utc) + timedelta(hours=2)
    other = cache.set_by_hash(
        "two", "text/plain", "openai", "file-2", expires_at=future
    )

    with patch("crewai_files.cache.upload_cache.datetime") as clock:
        clock.now.return_value = upload.uploaded_at + timedelta(seconds=61)
        assert cache.get_all_for_provider("openai") == [other]
        assert cache.clear_expired() == 1
        assert len(cache) == 1


def test_zero_ttl_keeps_entries_without_an_expiry() -> None:
    cache = UploadCache(ttl=0)
    upload = cache.set_by_hash("one", "text/plain", "openai", "file-1")
    with patch("crewai_files.cache.upload_cache.datetime") as clock:
        clock.now.return_value = upload.uploaded_at + timedelta(days=2)
        assert cache.get_by_hash("one", "openai") == upload

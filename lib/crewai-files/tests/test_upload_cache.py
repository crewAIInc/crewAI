"""Tests for upload cache."""

from datetime import datetime, timedelta, timezone

from crewai_files import FileBytes, ImageFile
from crewai_files.cache.upload_cache import CachedUpload, UploadCache


# Minimal valid PNG
MINIMAL_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x08\x00\x00\x00\x08"
    b"\x01\x00\x00\x00\x00\xf9Y\xab\xcd\x00\x00\x00\nIDATx\x9cc`\x00\x00"
    b"\x00\x02\x00\x01\xe2!\xbc3\x00\x00\x00\x00IEND\xaeB`\x82"
)


class TestCachedUpload:
    """Tests for CachedUpload dataclass."""

    def test_cached_upload_creation(self):
        """Test creating a cached upload."""
        now = datetime.now(timezone.utc)
        cached = CachedUpload(
            file_id="file-123",
            provider="gemini",
            file_uri="files/file-123",
            content_type="image/png",
            uploaded_at=now,
            expires_at=now + timedelta(hours=48),
        )

        assert cached.file_id == "file-123"
        assert cached.provider == "gemini"
        assert cached.file_uri == "files/file-123"
        assert cached.content_type == "image/png"

    def test_is_expired_false(self):
        """Test is_expired returns False for non-expired upload."""
        future = datetime.now(timezone.utc) + timedelta(hours=24)
        cached = CachedUpload(
            file_id="file-123",
            provider="gemini",
            file_uri=None,
            content_type="image/png",
            uploaded_at=datetime.now(timezone.utc),
            expires_at=future,
        )

        assert cached.is_expired() is False

    def test_is_expired_true(self):
        """Test is_expired returns True for expired upload."""
        past = datetime.now(timezone.utc) - timedelta(hours=1)
        cached = CachedUpload(
            file_id="file-123",
            provider="gemini",
            file_uri=None,
            content_type="image/png",
            uploaded_at=datetime.now(timezone.utc) - timedelta(hours=2),
            expires_at=past,
        )

        assert cached.is_expired() is True

    def test_is_expired_no_expiry(self):
        """Test is_expired returns False when no expiry set."""
        cached = CachedUpload(
            file_id="file-123",
            provider="anthropic",
            file_uri=None,
            content_type="image/png",
            uploaded_at=datetime.now(timezone.utc),
            expires_at=None,
        )

        assert cached.is_expired() is False


class TestUploadCache:
    """Tests for UploadCache class."""

    def test_cache_creation(self):
        """Test creating an empty cache."""
        cache = UploadCache()

        assert len(cache) == 0

    def test_set_and_get(self):
        """Test setting and getting cached uploads."""
        cache = UploadCache()
        file = ImageFile(source=FileBytes(data=MINIMAL_PNG, filename="test.png"))

        cache.set(
            file=file,
            provider="gemini",
            file_id="file-123",
            file_uri="files/file-123",
        )

        result = cache.get(file, "gemini")

        assert result is not None
        assert result.file_id == "file-123"
        assert result.provider == "gemini"

    def test_get_missing(self):
        """Test getting non-existent entry returns None."""
        cache = UploadCache()
        file = ImageFile(source=FileBytes(data=MINIMAL_PNG, filename="test.png"))

        result = cache.get(file, "gemini")

        assert result is None

    def test_get_different_provider(self):
        """Test getting with different provider returns None."""
        cache = UploadCache()
        file = ImageFile(source=FileBytes(data=MINIMAL_PNG, filename="test.png"))

        cache.set(file=file, provider="gemini", file_id="file-123")

        result = cache.get(file, "anthropic")  # Different provider

        assert result is None

    def test_remove(self):
        """Test removing cached entry."""
        cache = UploadCache()
        file = ImageFile(source=FileBytes(data=MINIMAL_PNG, filename="test.png"))

        cache.set(file=file, provider="gemini", file_id="file-123")
        removed = cache.remove(file, "gemini")

        assert removed is True
        assert cache.get(file, "gemini") is None

    def test_remove_missing(self):
        """Test removing non-existent entry returns False."""
        cache = UploadCache()
        file = ImageFile(source=FileBytes(data=MINIMAL_PNG, filename="test.png"))

        removed = cache.remove(file, "gemini")

        assert removed is False

    def test_remove_by_file_id(self):
        """Test removing by file ID."""
        cache = UploadCache()
        file = ImageFile(source=FileBytes(data=MINIMAL_PNG, filename="test.png"))

        cache.set(file=file, provider="gemini", file_id="file-123")
        removed = cache.remove_by_file_id("file-123", "gemini")

        assert removed is True
        assert len(cache) == 0

    def test_clear_expired(self):
        """Test clearing expired entries."""
        cache = UploadCache()
        file1 = ImageFile(source=FileBytes(data=MINIMAL_PNG, filename="test1.png"))
        file2 = ImageFile(
            source=FileBytes(data=MINIMAL_PNG + b"x", filename="test2.png")
        )

        past = datetime.now(timezone.utc) - timedelta(hours=1)
        future = datetime.now(timezone.utc) + timedelta(hours=24)

        cache.set(file=file1, provider="gemini", file_id="expired", expires_at=past)
        cache.set(file=file2, provider="gemini", file_id="valid", expires_at=future)

        removed = cache.clear_expired()

        assert removed == 1
        assert len(cache) == 1
        assert cache.get(file2, "gemini") is not None

    def test_clear(self):
        """Test clearing all entries."""
        cache = UploadCache()
        file = ImageFile(source=FileBytes(data=MINIMAL_PNG, filename="test.png"))

        cache.set(file=file, provider="gemini", file_id="file-123")
        cache.set(file=file, provider="anthropic", file_id="file-456")

        cleared = cache.clear()

        assert cleared == 2
        assert len(cache) == 0

    def test_clear_resets_eviction_order(self):
        """Entries added after clear must still obey max_entries."""
        cache = UploadCache(max_entries=2)
        for index in range(2):
            cache.set_by_hash(
                f"old-{index}", "text/plain", "gemini", file_id=f"old-{index}"
            )

        cache.clear()

        for index in range(3):
            cache.set_by_hash(
                f"new-{index}", "text/plain", "gemini", file_id=f"new-{index}"
            )

        assert len(cache) <= 2

    def test_get_all_for_provider(self):
        """Test getting all cached uploads for a provider."""
        cache = UploadCache()
        file1 = ImageFile(source=FileBytes(data=MINIMAL_PNG, filename="test1.png"))
        file2 = ImageFile(
            source=FileBytes(data=MINIMAL_PNG + b"x", filename="test2.png")
        )
        file3 = ImageFile(
            source=FileBytes(data=MINIMAL_PNG + b"xx", filename="test3.png")
        )

        cache.set(file=file1, provider="gemini", file_id="file-1")
        cache.set(file=file2, provider="gemini", file_id="file-2")
        cache.set(file=file3, provider="anthropic", file_id="file-3")

        gemini_uploads = cache.get_all_for_provider("gemini")
        anthropic_uploads = cache.get_all_for_provider("anthropic")

        assert len(gemini_uploads) == 2
        assert len(anthropic_uploads) == 1


class TestNoEagerCrewaiImport:
    """crewai-files must not hard-import crewai at module load.

    parse_cache_url is only needed for the Valkey backend path and must be
    imported lazily there, so `import crewai_files` works without crewai
    installed (preserving the crewai[file-processing] -> crewai-files direction).
    """

    def test_parse_cache_url_not_bound_at_module_level(self) -> None:
        import crewai_files.cache.upload_cache as mod

        # A module-level `from crewai... import parse_cache_url` would leave the
        # name bound on the module. Lazy import inside _create_backend does not.
        assert not hasattr(mod, "parse_cache_url")

    def test_default_memory_backend_needs_no_crewai(self) -> None:
        from crewai_files.cache.upload_cache import UploadCache

        # Default (in-memory) cache path must not touch the Valkey helper.
        cache = UploadCache()
        assert cache is not None


class TestExpiredTtlFloor:
    """A past/sub-second expires_at must map to a real (>=1s) TTL, not 0 —
    otherwise the Valkey backend treats it as never-expire and the entry
    persists forever.
    """

    def test_past_expires_at_yields_positive_ttl(self) -> None:
        import asyncio
        from unittest.mock import AsyncMock

        cache = UploadCache()
        captured: dict[str, int] = {}

        async def fake_set(key: str, value: object, ttl: int) -> None:
            captured["ttl"] = ttl

        cache._backend.set = AsyncMock(side_effect=fake_set)  # type: ignore[method-assign]

        file = ImageFile(source=FileBytes(data=MINIMAL_PNG, filename="test.png"))
        past = datetime.now(timezone.utc) - timedelta(seconds=10)

        asyncio.run(
            cache.aset(
                file=file,
                provider="gemini",
                file_id="file-123",
                file_uri="files/file-123",
                expires_at=past,
            )
        )

        assert captured["ttl"] >= 1


class TestAiocacheBackendClearNamespace:
    """AiocacheBackend.clear must scope to its namespace, not FLUSHDB the whole
    shared Redis/Valkey database.
    """

    def test_clear_passes_namespace(self) -> None:
        import asyncio
        from unittest.mock import AsyncMock, MagicMock

        from crewai_files.cache.upload_cache import AiocacheBackend

        fake_cache = MagicMock()
        fake_cache.namespace = "crewai_uploads"
        fake_cache.clear = AsyncMock()

        backend = AiocacheBackend(fake_cache)
        asyncio.run(backend.clear())

        # Namespace-scoped clear (KEYS ns:* + DELETE), never a bare FLUSHDB.
        fake_cache.clear.assert_awaited_once_with(namespace="crewai_uploads")

    def test_clear_without_namespace_falls_back(self) -> None:
        import asyncio
        from unittest.mock import AsyncMock, MagicMock

        from crewai_files.cache.upload_cache import AiocacheBackend

        fake_cache = MagicMock()
        fake_cache.namespace = ""
        fake_cache.clear = AsyncMock()

        backend = AiocacheBackend(fake_cache)
        asyncio.run(backend.clear())

        fake_cache.clear.assert_awaited_once_with()


class TestClearRemovesUntrackedEntries:
    """clear() must empty the backend namespace, including entries this
    instance never tracked (written by another process or a previous run).
    """

    def test_clear_removes_entry_written_by_another_instance(self) -> None:
        import asyncio

        now = datetime.now(timezone.utc)
        upload = CachedUpload(
            file_id="file-other",
            provider="gemini",
            file_uri=None,
            content_type="image/png",
            uploaded_at=now,
            expires_at=now + timedelta(hours=1),
        )
        cache = UploadCache(namespace="test_clear_untracked")

        async def scenario() -> CachedUpload | None:
            # Write straight to the backend so this UploadCache does not track it.
            await cache._backend.set("upload:gemini:abc", upload, ttl=3600)
            # Sanity check: the entry is visible before clear().
            assert await cache.aget_by_hash("abc", "gemini") is not None
            await cache.aclear()
            return await cache.aget_by_hash("abc", "gemini")

        assert asyncio.run(scenario()) is None

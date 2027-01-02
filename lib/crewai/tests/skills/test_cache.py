"""Tests for SkillCacheManager."""

from __future__ import annotations

import gzip
import io
import json
import tarfile
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from crewai.skills.cache import SkillCacheManager, _safe_extractall


def _make_tar_gz(files: dict[str, str]) -> bytes:
    """Build an in-memory .tar.gz containing the given filename → content mapping."""
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        gz_buf = io.BytesIO()
        with tarfile.open(fileobj=gz_buf, mode="w") as tf:
            for name, content in files.items():
                data = content.encode()
                info = tarfile.TarInfo(name=name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        gz.write(gz_buf.getvalue())
    buf.seek(0)
    # Re-create properly: gzip wrapping a tar stream
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tf:
        for name, content in files.items():
            data = content.encode()
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return out.getvalue()


def _tar_from_members(build) -> tarfile.TarFile:
    """Build an in-memory tar archive via `build(tf)` and return it for reading."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        build(tf)
    buf.seek(0)
    return tarfile.open(fileobj=buf, mode="r")


class TestSkillCacheManager:
    def test_get_cached_path_missing(self, tmp_path: Path) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        assert cache.get_cached_path("acme", "my-skill") is None

    def test_store_and_retrieve(self, tmp_path: Path) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        archive = _make_tar_gz({"SKILL.md": "---\nname: my-skill\n---\nHello"})
        dest = cache.store("acme", "my-skill", "1.0.0", archive)

        assert dest.is_dir()
        assert (dest / "SKILL.md").exists()

        retrieved = cache.get_cached_path("acme", "my-skill")
        assert retrieved == dest

    def test_get_cached_path_matches_a_requested_version(self, tmp_path: Path) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        archive = _make_tar_gz({"SKILL.md": "---\nname: my-skill\n---\nHello"})
        dest = cache.store("acme", "my-skill", "1.0.0", archive)

        assert cache.get_cached_path("acme", "my-skill", version="1.0.0") == dest
        # A leading "v" on either side describes the same version.
        assert cache.get_cached_path("acme", "my-skill", version="v1.0.0") == dest

    def test_get_cached_path_misses_a_different_version(self, tmp_path: Path) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        archive = _make_tar_gz({"SKILL.md": "---\nname: my-skill\n---\nHello"})
        cache.store("acme", "my-skill", "1.0.0", archive)

        assert cache.get_cached_path("acme", "my-skill", version="2.0.0") is None

    def test_get_cached_path_misses_when_the_recorded_version_is_not_a_string(
        self, tmp_path: Path
    ) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        archive = _make_tar_gz({"SKILL.md": "---\nname: my-skill\n---\nHello"})
        dest = cache.store("acme", "my-skill", "1.0.0", archive)
        meta_file = dest / ".crewai_meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        meta["version"] = 1.0
        meta_file.write_text(json.dumps(meta), encoding="utf-8")

        assert cache.get_cached_path("acme", "my-skill", version="1.0.0") is None

    def test_get_cached_path_misses_when_metadata_is_not_valid_utf8(
        self, tmp_path: Path
    ) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        archive = _make_tar_gz({"SKILL.md": "---\nname: my-skill\n---\nHello"})
        dest = cache.store("acme", "my-skill", "1.0.0", archive)
        (dest / ".crewai_meta.json").write_bytes(b"\x80\x81")

        assert cache.get_cached_path("acme", "my-skill", version="1.0.0") is None

    def test_get_cached_path_misses_when_metadata_is_not_an_object(
        self, tmp_path: Path
    ) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        archive = _make_tar_gz({"SKILL.md": "---\nname: my-skill\n---\nHello"})
        dest = cache.store("acme", "my-skill", "1.0.0", archive)
        (dest / ".crewai_meta.json").write_text("[]", encoding="utf-8")

        assert cache.get_cached_path("acme", "my-skill", version="1.0.0") is None

    def test_get_cached_path_misses_when_the_cached_version_is_unknown(
        self, tmp_path: Path
    ) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        archive = _make_tar_gz({"SKILL.md": "---\nname: my-skill\n---\nHello"})
        dest = cache.store("acme", "my-skill", None, archive)

        # Unversioned entries still satisfy unpinned lookups.
        assert cache.get_cached_path("acme", "my-skill") == dest
        # ...but can't confirm a pin, so a pinned lookup re-resolves.
        assert cache.get_cached_path("acme", "my-skill", version="1.0.0") is None

    def test_store_writes_metadata(self, tmp_path: Path) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        archive = _make_tar_gz({"SKILL.md": "content"})
        dest = cache.store("acme", "my-skill", "2.3.4", archive)

        meta_file = dest / ".crewai_meta.json"
        assert meta_file.exists()
        meta = json.loads(meta_file.read_text())
        assert meta["org"] == "acme"
        assert meta["name"] == "my-skill"
        assert meta["version"] == "2.3.4"
        assert "installed_at" in meta

    def test_store_overwrites_previous_version(self, tmp_path: Path) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        archive_v1 = _make_tar_gz({"SKILL.md": "v1", "extra.txt": "old"})
        cache.store("acme", "my-skill", "1.0.0", archive_v1)

        archive_v2 = _make_tar_gz({"SKILL.md": "v2"})
        dest = cache.store("acme", "my-skill", "2.0.0", archive_v2)

        assert not (dest / "extra.txt").exists()
        assert (dest / "SKILL.md").read_text() == "v2"

        meta = json.loads((dest / ".crewai_meta.json").read_text())
        assert meta["version"] == "2.0.0"

    def test_list_cached_empty(self, tmp_path: Path) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        assert cache.list_cached() == []

    def test_list_cached(self, tmp_path: Path) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        archive = _make_tar_gz({"SKILL.md": "x"})
        cache.store("acme", "skill-a", "1.0.0", archive)
        cache.store("acme", "skill-b", "0.1.0", archive)
        cache.store("other-org", "skill-c", None, archive)

        entries = cache.list_cached()
        names = {e["name"] for e in entries}
        assert names == {"skill-a", "skill-b", "skill-c"}

    @pytest.mark.parametrize("metadata", [b"\xff\xfe", b"{invalid json"])
    def test_list_cached_skips_unreadable_metadata(
        self, tmp_path: Path, metadata: bytes
    ) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        archive = _make_tar_gz({"SKILL.md": "content"})
        broken = cache.store("acme", "a-broken", "1.0.0", archive)
        healthy = cache.store("acme", "z-healthy", "1.0.0", archive)
        (broken / ".crewai_meta.json").write_bytes(metadata)
        expected = json.loads((healthy / ".crewai_meta.json").read_text())

        assert cache.list_cached() == [expected]
        assert (broken / ".crewai_meta.json").read_bytes() == metadata

    def test_invalidate_existing(self, tmp_path: Path) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        archive = _make_tar_gz({"SKILL.md": "x"})
        cache.store("acme", "my-skill", "1.0.0", archive)

        removed = cache.invalidate("acme", "my-skill")
        assert removed is True
        assert cache.get_cached_path("acme", "my-skill") is None

    def test_invalidate_missing(self, tmp_path: Path) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        removed = cache.invalidate("acme", "ghost-skill")
        assert removed is False

    def test_store_version_none(self, tmp_path: Path) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        archive = _make_tar_gz({"SKILL.md": "x"})
        dest = cache.store("acme", "my-skill", None, archive)
        meta = json.loads((dest / ".crewai_meta.json").read_text())
        assert meta["version"] is None

    @pytest.mark.parametrize(
        "broken",
        [
            b"not an archive",
            _make_tar_gz({"SKILL.md": "partial", "../escape.txt": "x"}),
        ],
        ids=["unreadable", "rejected-member"],
    )
    def test_failed_store_keeps_the_installed_skill(
        self, tmp_path: Path, broken: bytes
    ) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        dest = cache.store(
            "acme", "my-skill", "1.0.0", _make_tar_gz({"SKILL.md": "v1", "a.txt": "a"})
        )
        before = {path.name: path.read_bytes() for path in dest.iterdir()}

        with pytest.raises((ValueError, tarfile.TarError, zipfile.BadZipFile)):
            cache.store("acme", "my-skill", "2.0.0", broken)

        assert {path.name: path.read_bytes() for path in dest.iterdir()} == before
        assert list(dest.parent.iterdir()) == [dest]

    def test_failed_first_store_is_a_cache_miss(self, tmp_path: Path) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)

        with pytest.raises(zipfile.BadZipFile):
            cache.store("acme", "my-skill", "1.0.0", b"not an archive")

        assert cache.get_cached_path("acme", "my-skill") is None
        assert list((tmp_path / "acme").iterdir()) == []

    def test_concurrent_stores_leave_one_complete_skill(self, tmp_path: Path) -> None:
        cache = SkillCacheManager(cache_root=tmp_path)
        archives = {
            version: _make_tar_gz(
                {"SKILL.md": version}
                | {f"references/{i}.md": version for i in range(20)}
            )
            for version in ("1.0.0", "2.0.0", "3.0.0", "4.0.0")
        }
        start = threading.Barrier(len(archives))

        def store(version: str) -> None:
            start.wait(timeout=10)
            cache.store("acme", "my-skill", version, archives[version])

        with ThreadPoolExecutor(len(archives)) as pool:
            list(pool.map(store, archives))

        dest = tmp_path / "acme" / "my-skill"
        version = json.loads((dest / ".crewai_meta.json").read_text())["version"]
        references = list((dest / "references").iterdir())
        assert len(references) == 20
        assert {path.read_text() for path in references} == {version}
        assert list(dest.parent.iterdir()) == [dest]


def test_safe_extractall_blocks_symlink_escaping_cache_destination(
    tmp_path: Path,
) -> None:
    """A symlink whose target escapes dest is rejected before extraction."""
    outside = tmp_path / "outside"
    outside.mkdir()
    dest = tmp_path / "dest"
    dest.mkdir()

    def build(tf: tarfile.TarFile) -> None:
        link = tarfile.TarInfo("link")
        link.type = tarfile.SYMTYPE
        link.linkname = str(outside)
        tf.addfile(link)
        payload = b"pwned"
        info = tarfile.TarInfo("link/evil.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    with _tar_from_members(build) as tf:
        with pytest.raises(ValueError, match="Blocked link member"):
            _safe_extractall(tf, dest)

    assert not (outside / "evil.txt").exists()


def test_safe_extractall_blocks_hardlink_escaping_cache_destination(
    tmp_path: Path,
) -> None:
    """A hardlink whose target escapes dest is rejected."""
    dest = tmp_path / "dest"
    dest.mkdir()

    def build(tf: tarfile.TarFile) -> None:
        link = tarfile.TarInfo("escape")
        link.type = tarfile.LNKTYPE
        link.linkname = "../outside.txt"
        tf.addfile(link)

    with _tar_from_members(build) as tf:
        with pytest.raises(ValueError, match="Blocked link member"):
            _safe_extractall(tf, dest)


def test_safe_extractall_blocks_special_cache_tar_member(tmp_path: Path) -> None:
    """Special tar members such as FIFOs are rejected."""
    dest = tmp_path / "dest"
    dest.mkdir()

    def build(tf: tarfile.TarFile) -> None:
        fifo = tarfile.TarInfo("pipe")
        fifo.type = tarfile.FIFOTYPE
        tf.addfile(fifo)

    with _tar_from_members(build) as tf:
        with pytest.raises(ValueError, match="unsupported tar member"):
            _safe_extractall(tf, dest)


def test_safe_extractall_refuses_cache_links_with_upgrade_hint(tmp_path: Path) -> None:
    """Even a link that stays inside dest is refused; filter="data" handles it."""
    dest = tmp_path / "dest"
    dest.mkdir()

    def build(tf: tarfile.TarFile) -> None:
        payload = b"hi"
        info = tarfile.TarInfo("real.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
        link = tarfile.TarInfo("alias.txt")
        link.type = tarfile.SYMTYPE
        link.linkname = "real.txt"
        tf.addfile(link)

    with _tar_from_members(build) as tf:
        with pytest.raises(
            ValueError, match=r"Python 3\.10\.12\+, 3\.11\.4\+, or 3\.12\+"
        ):
            _safe_extractall(tf, dest)

    assert list(dest.iterdir()) == []


def test_safe_extractall_blocks_member_written_through_cache_symlink_chain(
    tmp_path: Path,
) -> None:
    """Self-referential symlinks followed by a regular member must not escape."""
    dest = tmp_path / "cache" / "skill"
    dest.mkdir(parents=True)

    def build(tf: tarfile.TarFile) -> None:
        link = tarfile.TarInfo("sub/up")
        link.type = tarfile.SYMTYPE
        link.linkname = ".."
        tf.addfile(link)
        payload = b"pwned"
        info = tarfile.TarInfo("sub/up/up/../evil.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    with _tar_from_members(build) as tf:
        with pytest.raises(ValueError, match="Blocked link member 'sub/up'"):
            _safe_extractall(tf, dest)

    assert not (tmp_path / "cache" / "evil.txt").exists()


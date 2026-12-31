import os
from pathlib import Path

import pytest

from crewai_tools.tools.directory_read_tool import directory_read_tool
from crewai_tools.tools.directory_read_tool.directory_read_tool import (
    DirectoryReadTool,
)


def test_lists_actual_path_when_descendant_repeats_base_path(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    base = tmp_path / "workspace"
    repeated = base / base.relative_to(base.anchor)
    repeated.mkdir(parents=True)
    target = repeated / "sentinel.txt"
    target.write_text("content", encoding="utf-8")

    result = DirectoryReadTool()._run(directory=str(base))

    assert result == f"File paths: \n-{target}"
    assert target.exists()


@pytest.mark.skipif(os.sep != "/", reason="POSIX filesystem root")
def test_lists_filesystem_root_instead_of_empty_path(monkeypatch) -> None:
    # The validated root "/" must reach os.walk unchanged; stripping its
    # trailing slash would walk "" and silently report no files. Stub the
    # walk so the test does not traverse the real root.
    monkeypatch.chdir(os.sep)
    walked: list[str] = []

    def fake_walk(top: str):
        walked.append(top)
        yield (top, [], ["sentinel.txt"])

    monkeypatch.setattr(directory_read_tool.os, "walk", fake_walk)

    result = DirectoryReadTool()._run(directory=".")

    assert walked == [os.sep]
    assert result == f"File paths: \n-{os.path.join(os.sep, 'sentinel.txt')}"


def test_empty_directory_reports_no_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()

    result = DirectoryReadTool()._run(directory=str(empty))

    assert result == "File paths: \n(no files)"

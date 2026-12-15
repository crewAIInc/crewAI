import ntpath
import os
from pathlib import Path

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


def test_filesystem_root_is_not_stripped_to_empty_path(monkeypatch) -> None:
    monkeypatch.chdir(os.sep)
    walked: list[str] = []

    def fake_walk(directory: str):
        walked.append(directory)
        yield directory, [], ["sentinel.txt"]

    monkeypatch.setattr(directory_read_tool.os, "walk", fake_walk)

    result = DirectoryReadTool()._run(directory=os.sep)

    assert walked == [os.sep]
    assert result == f"File paths: \n-{os.path.join(os.sep, 'sentinel.txt')}"


def test_empty_directory_lists_no_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()

    result = DirectoryReadTool()._run(directory=str(empty))

    assert result == "File paths: \n"


def test_windows_drive_root_is_not_stripped_to_drive(monkeypatch) -> None:
    walked: list[str] = []

    def fake_walk(directory: str):
        walked.append(directory)
        yield directory, [], ["sentinel.txt"]

    monkeypatch.setattr(
        directory_read_tool, "validate_directory_path", lambda path: path
    )
    monkeypatch.setattr(directory_read_tool.os, "sep", "\\")
    monkeypatch.setattr(
        directory_read_tool.os.path, "splitdrive", ntpath.splitdrive
    )
    monkeypatch.setattr(directory_read_tool.os, "walk", fake_walk)

    DirectoryReadTool()._run(directory="C:\\")

    assert walked == ["C:\\"]

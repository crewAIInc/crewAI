from pathlib import Path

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


def test_empty_directory_reports_no_files(tmp_path: Path) -> None:
    result = DirectoryReadTool()._run(directory=str(tmp_path))

    assert result == "File paths: \n(no files found)"


def test_root_directory_is_not_stripped_to_empty(monkeypatch) -> None:
    monkeypatch.setattr(
        "crewai_tools.tools.directory_read_tool.directory_read_tool."
        "validate_directory_path",
        lambda path: "/",
    )
    monkeypatch.setattr(
        "crewai_tools.tools.directory_read_tool.directory_read_tool.os.walk",
        lambda directory: iter([(directory, [], ["a.txt"])]),
    )

    result = DirectoryReadTool()._run(directory="/")

    assert result == "File paths: \n-/a.txt"

from pathlib import Path
import tarfile
import zipfile

from crewai_tools.tools.files_compressor_tool.files_compressor_tool import (
    FileCompressorTool,
)
import pytest


def test_zip_inside_input_directory_excludes_itself(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.txt").write_text("hello", encoding="utf-8")

    result = FileCompressorTool()._run(
        input_path="data",
        output_path="data/out.zip",
        format="zip",
        overwrite=True,
    )

    assert "Successfully compressed" in result
    with zipfile.ZipFile(data / "out.zip") as archive:
        assert archive.namelist() == ["a.txt"]
        assert archive.read("a.txt") == b"hello"


def test_output_same_as_input_file_is_rejected(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "archive.zip"
    source.write_bytes(b"original")

    result = FileCompressorTool()._run(
        input_path="archive.zip",
        output_path="archive.zip",
        format="zip",
        overwrite=True,
    )

    assert "must not be the same" in result
    assert source.read_bytes() == b"original"


@pytest.mark.parametrize("input_path", ["data", "alias"])
def test_tar_excludes_nested_output_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, input_path: str
) -> None:
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.txt").write_text("hello", encoding="utf-8")
    if input_path == "alias":
        (tmp_path / "alias").symlink_to(data, target_is_directory=True)

    result = FileCompressorTool()._run(
        input_path=input_path, output_path="data/backups/daily/out.tar", format="tar"
    )

    assert "Successfully compressed" in result
    with tarfile.open(data / "backups/daily/out.tar") as archive:
        assert [member.name for member in archive if member.isfile()] == ["data/a.txt"]

from pathlib import Path
import zipfile

from crewai_tools.tools.files_compressor_tool.files_compressor_tool import (
    FileCompressorTool,
)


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


def test_zip_keeps_empty_directories(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    (data / "empty").mkdir(parents=True)
    (data / "nested" / "also_empty").mkdir(parents=True)
    (data / "a.txt").write_text("hello", encoding="utf-8")

    result = FileCompressorTool()._run(
        input_path="data",
        output_path="out.zip",
        format="zip",
        overwrite=True,
    )

    assert "Successfully compressed" in result
    with zipfile.ZipFile(tmp_path / "out.zip") as archive:
        assert sorted(archive.namelist()) == [
            "a.txt",
            "empty/",
            "nested/also_empty/",
        ]


def test_zip_keeps_empty_root_directory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()

    result = FileCompressorTool()._run(
        input_path="data",
        output_path="out.zip",
        format="zip",
        overwrite=True,
    )

    assert "Successfully compressed" in result
    with zipfile.ZipFile(tmp_path / "out.zip") as archive:
        assert archive.namelist() == ["data/"]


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

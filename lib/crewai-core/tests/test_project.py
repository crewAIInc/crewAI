from __future__ import annotations

from pathlib import Path

from crewai_core.project import (
    get_or_create_project_id,
    get_project_description,
    get_project_id,
    get_project_name,
)
import pytest


def test_project_attributes_read_a_non_ascii_pyproject(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        "[project]\n"
        'name = "research_crew"\n'
        'description = "数据分析团队 · Café"\n'
        'dependencies = ["crewai[tools]"]\n',
        encoding="utf-8",
    )

    assert get_project_name(str(pyproject), require=True) == "research_crew"
    assert get_project_description(str(pyproject)) == "数据分析团队 · Café"


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"\xff\xfe[tool.crewai]\n",
        b'[tool.crewai]\nproject_id = "\x80\x81"\n',
    ],
)
def test_get_project_id_returns_none_on_non_utf8_pyproject(
    tmp_path: Path, raw_bytes: bytes
) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_bytes(raw_bytes)

    assert get_project_id(pyproject) is None


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"\xff\xfe[tool.crewai]\n",
        b'[tool.crewai]\nproject_id = "\x80\x81"\n',
    ],
)
def test_get_or_create_project_id_returns_none_and_preserves_non_utf8_pyproject(
    tmp_path: Path, raw_bytes: bytes
) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_bytes(raw_bytes)

    assert get_or_create_project_id(pyproject) is None
    assert pyproject.read_bytes() == raw_bytes


def test_get_or_create_project_id_mints_and_reads_valid_utf8_pyproject(
    tmp_path: Path,
) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text("[tool.crewai]\n", encoding="utf-8")

    minted = get_or_create_project_id(pyproject)
    assert minted is not None
    assert get_project_id(pyproject) == minted


def test_get_or_create_project_id_does_not_write_into_multiline_string(
    tmp_path: Path,
) -> None:
    pyproject = tmp_path / "pyproject.toml"
    content = (
        '[tool.crewai]\ndescription = """\n[not-a-table]\nhello\n"""\ntype = "crew"\n'
    )
    pyproject.write_text(content, encoding="utf-8")

    result = get_or_create_project_id(pyproject)

    # Either the id is safely minted into [tool.crewai], or nothing is
    # written at all; the multiline string must never be polluted and a
    # returned id must be readable back.
    if result is None:
        assert pyproject.read_text(encoding="utf-8") == content
    else:
        assert get_project_id(pyproject) == result
        assert "[not-a-table]\nhello" in pyproject.read_text(encoding="utf-8")

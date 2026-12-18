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


@pytest.mark.parametrize(
    ("requirement", "expected"),
    [
        ("CrewAI[tools]>=1.0", "research"),
        ("CREWAI @ https://example.com/crew.whl", "research"),
        ("crewai-tools", None),
        ("other @ https://example.com/crewai.whl", None),
    ],
)
def test_project_dependency_checks_the_distribution_name(
    tmp_path: Path, requirement: str, expected: str | None
) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(
        f'[project]\nname = "research"\ndependencies = ["{requirement}"]\n',
        encoding="utf-8",
    )

    assert get_project_name(str(path)) == expected


def test_project_name_ignores_unparseable_sibling_requirement(tmp_path: Path) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(
        '[project]\nname = "research"\ndependencies = ["bad requirement", "crewai"]\n',
        encoding="utf-8",
    )

    assert get_project_name(str(path), require=True) == "research"

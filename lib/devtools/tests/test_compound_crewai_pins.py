from pathlib import Path

from crewai_devtools.cli import (
    _crewai_requirement_pin,
    _update_repo_workflows_crewai_pins,
    _validate_deployment_repo_crewai_pin,
)
import pytest
import yaml


@pytest.mark.parametrize(
    "requirement",
    ["crewai==2.0.0,!=1.0.0", "crewai>=1.0,==2.0.0", "crewai==2.0.0, <3.0"],
)
def test_compatible_compound_pin_passes_deployment_validation(
    tmp_path: Path, requirement
):
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "test.yml").write_text(
        yaml.safe_dump({"run": f"uv pip install '{requirement}'"}), encoding="utf-8"
    )
    _update_repo_workflows_crewai_pins(tmp_path, "2.0.0")

    _validate_deployment_repo_crewai_pin(
        tmp_path, '[project]\ndependencies = ["requests>=2"]\n', "2.0.0"
    )


@pytest.mark.parametrize(
    "requirement",
    [
        "crewai>=1.0",
        "crewai==2.*",
        "crewai==2.0.0,!=2.0.0",
        "crewai==2.0.0,<2",
        "crewai==2.0.0,==3.0.0",
    ],
)
def test_non_exact_or_conflicting_pins_are_rejected(requirement):
    assert _crewai_requirement_pin(requirement) == ""


@pytest.mark.parametrize(
    ("requirement", "expected"),
    [
        ("crewai[tools]==2.0.0", "2.0.0"),
        ("crewai>=2.0.0a1,==2.0.0a1", "2.0.0a1"),
        ("crewai==2.0.0; python_version >= '3.10'", "2.0.0"),
        ("crewai-tools==2.0.0", None),
        ("requests>=2", None),
        ("crewai==invalid", ""),
    ],
)
def test_plain_pin_prerelease_marker_and_other_requirements(requirement, expected):
    assert _crewai_requirement_pin(requirement) == expected

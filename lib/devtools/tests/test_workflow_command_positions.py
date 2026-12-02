from pathlib import Path

from crewai_devtools.cli import (
    _update_repo_workflows_crewai_pins,
    _validate_deployment_repo_crewai_pin,
    _workflow_crewai_requirements,
)
import pytest
import yaml


@pytest.mark.parametrize("printing_command", ["echo", "printf '%s\\n'"])
def test_printed_install_is_not_an_effective_dependency(
    tmp_path: Path, printing_command
):
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "test.yml").write_text(
        yaml.safe_dump(
            {
                "run": f"{printing_command} pip install crewai==1.0.0\nuv pip install crewai==2.0.0"
            }
        ),
        encoding="utf-8",
    )
    _update_repo_workflows_crewai_pins(tmp_path, "2.0.0")

    _validate_deployment_repo_crewai_pin(
        tmp_path, '[project]\ndependencies = ["requests>=2"]\n', "2.0.0"
    )


def test_printing_an_install_does_not_satisfy_required_dependency(tmp_path: Path):
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "test.yml").write_text("run: echo pip install crewai==2.0.0\n")

    with pytest.raises(RuntimeError, match="No effective CrewAI dependency"):
        _validate_deployment_repo_crewai_pin(
            tmp_path, '[project]\ndependencies = ["requests>=2"]\n', "2.0.0"
        )


@pytest.mark.parametrize("separator", ["\n", ";", "&&", "||", "|", ";\n"])
@pytest.mark.parametrize(
    "installer",
    [
        "pip install",
        "pip3 install",
        "uv pip install",
        "uv add",
        "python -m pip install",
        "python3 -m pip install",
    ],
)
def test_real_install_after_command_separator_is_collected(separator, installer):
    content = yaml.safe_dump(
        {"run": f"echo ready {separator} {installer} crewai==2.0.0"}
    )

    assert _workflow_crewai_requirements(content) == [("crewai==2.0.0", "2.0.0")]


@pytest.mark.parametrize("prefix", ["", "PIP_NO_INPUT=1 ", "env PIP_NO_INPUT=1 "])
def test_install_at_start_with_environment_prefix(prefix):
    content = yaml.safe_dump({"run": f"{prefix}uv pip install crewai==2.0.0"})

    assert _workflow_crewai_requirements(content) == [("crewai==2.0.0", "2.0.0")]

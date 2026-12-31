"""Workflow ``run:`` pins keep their requirement delimiters when repinned."""

from crewai_devtools.cli import _repin_crewai_install
import pytest


@pytest.mark.parametrize(
    ("command", "expected"),
    (
        (
            "uv pip install \"crewai[tools]==1.2.3; python_version >= '3.10'\"",
            "uv pip install \"crewai[tools]==9.9.9; python_version >= '3.10'\"",
        ),
        (
            "uv pip install 'crewai[tools]==1.2.3;python_version>=\"3.10\"'",
            "uv pip install 'crewai[tools]==9.9.9;python_version>=\"3.10\"'",
        ),
    ),
)
def test_repin_keeps_environment_marker(command: str, expected: str) -> None:
    """Everything from the ``;`` on is the requirement's marker, not its version.

    The old version scan ran to the next quote or space, so it swallowed the
    ``;`` and left the marker glued to the new version, which pip rejects.
    """
    assert _repin_crewai_install(command, "9.9.9") == expected


def test_repin_keeps_a_plain_pin() -> None:
    command = 'uv pip install "crewai[a2a]==1.14.0"'

    assert _repin_crewai_install(command, "2.0.0") == (
        'uv pip install "crewai[a2a]==2.0.0"'
    )

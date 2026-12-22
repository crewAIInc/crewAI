"""Pin e2b-code-interpreter so it matches the e2b extra on each Python.

Python 3.11+ installs e2b 2.64, which removed ``Sandbox._transport``.
``e2b-code-interpreter`` 2.6 still reads that attribute, so ``E2BPythonTool``
raises ``AttributeError`` on every call. Releases from 2.11 onward track the
new SDK and require Python >= 3.11, so older interpreters stay on the 2.6 line.
"""

from __future__ import annotations

from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version


try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

_PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
_PACKAGE = "e2b-code-interpreter"
_LEGACY_PYTHON = "3.10"
_MODERN_PYTHONS = ("3.11", "3.12", "3.13")
_FIXED_FLOOR = Version("2.11")
_LEGACY_RELEASE = Version("2.6.2")


def _e2b_extra() -> list[str]:
    """Return the ``[e2b]`` optional-dependency lines from crewai-tools."""
    with _PYPROJECT.open("rb") as handle:
        project = tomllib.load(handle)
    extra = project["project"]["optional-dependencies"]["e2b"]
    if not isinstance(extra, list) or not all(isinstance(item, str) for item in extra):
        raise AssertionError("e2b extra must be a list of requirement strings")
    return extra


def _interpreter_requirements(extra: list[str]) -> list[Requirement]:
    """Return parsed ``e2b-code-interpreter`` requirements from the extra."""
    return [Requirement(item) for item in extra if Requirement(item).name == _PACKAGE]


def _applies(requirement: Requirement, python_version: str) -> bool:
    """Whether ``requirement`` is selected for ``python_version``."""
    if requirement.marker is None:
        return True
    return bool(requirement.marker.evaluate({"python_version": python_version}))


def _lower_bound(requirement: Requirement) -> Version | None:
    """Inclusive floor of a specifier (``>=``, ``==``, or ``~=``)."""
    floor: Version | None = None
    for specifier in requirement.specifier:
        if specifier.operator not in {">=", "==", "~="}:
            continue
        version = Version(specifier.version)
        floor = version if floor is None else max(floor, version)
    return floor


def test_python_311_code_interpreter_lower_bound_is_at_least_2_11() -> None:
    """Python >= 3.11 must not resolve e2b-code-interpreter below 2.11."""
    requirements = _interpreter_requirements(_e2b_extra())
    assert requirements, "the e2b extra must depend on e2b-code-interpreter"

    for python_version in _MODERN_PYTHONS:
        selected = [
            requirement
            for requirement in requirements
            if _applies(requirement, python_version)
        ]
        assert selected, (
            f"Python {python_version} must select an e2b-code-interpreter pin"
        )
        for requirement in selected:
            floor = _lower_bound(requirement)
            assert floor is not None and floor >= _FIXED_FLOOR, (
                f"{requirement} applies on Python {python_version} "
                f"but its lower bound is {floor}, expected >= {_FIXED_FLOOR}"
            )
            assert not requirement.specifier.contains(str(_LEGACY_RELEASE))


def test_unconditional_code_interpreter_2_6_pin_is_absent() -> None:
    """The old ``~=2.6.0`` pin must not apply to every Python version."""
    for item in _e2b_extra():
        normalized = " ".join(item.split())
        applies_to_every_python = "python_version" not in normalized
        assert not (
            normalized.startswith(f"{_PACKAGE}~=2.6.0") and applies_to_every_python
        ), f"unconditional e2b-code-interpreter~=2.6.0 pin is still present: {item!r}"

    for requirement in _interpreter_requirements(_e2b_extra()):
        if requirement.marker is None:
            assert "~=2.6" not in str(requirement.specifier)


def test_python_310_code_interpreter_may_stay_on_2_6_line() -> None:
    """Python < 3.11 keeps a 2.6 interpreter; 2.11+ requires Python >= 3.11."""
    selected = [
        requirement
        for requirement in _interpreter_requirements(_e2b_extra())
        if _applies(requirement, _LEGACY_PYTHON)
    ]
    assert selected, "Python < 3.11 must still select an e2b-code-interpreter pin"
    for requirement in selected:
        assert requirement.specifier.contains(str(_LEGACY_RELEASE)), (
            f"{requirement} drops the 2.6 line on Python {_LEGACY_PYTHON}"
        )
        floor = _lower_bound(requirement)
        assert floor is not None and floor < _FIXED_FLOOR

import os
from pathlib import Path
import re
import shutil
from typing import Any

import click
import tomli_w

from crewai_cli.utils import read_toml


_NOTHING_TO_CONVERT = """\
Nothing to convert: `crewai update` only converts projects with a [tool.poetry] table to uv.
It does not upgrade CrewAI.
To upgrade CrewAI:
  CLI:     uv tool upgrade crewai
  Project: crewai install --upgrade-package crewai --upgrade-package crewai-tools
For a new major version, see https://docs.crewai.com/en/guides/migration/upgrading-crewai"""


def update_crew() -> None:
    """Convert the Poetry project in the current directory to uv.

    Does not upgrade CrewAI. Without a ``[tool.poetry]`` table in
    ``./pyproject.toml`` nothing is written and the upgrade commands are printed.
    """
    pyproject = Path("pyproject.toml")
    if not pyproject.exists() or not read_toml(pyproject).get("tool", {}).get("poetry"):
        click.echo(_NOTHING_TO_CONVERT)
        return

    migrate_pyproject("pyproject.toml", "pyproject.toml")
    click.echo(
        "Converted pyproject.toml to uv; the original is saved as pyproject-old.toml. "
        "Run `crewai install` to install the dependencies."
    )


def migrate_pyproject(input_file: str, output_file: str) -> None:
    """
    Migrate the pyproject.toml to the new format.

    This function is used to migrate the pyproject.toml to the new format.
    And it will be used to migrate the pyproject.toml to the new format when uv is used.
    When the time comes that uv supports the new format, this function will be deprecated.
    """
    poetry_data = {}
    pyproject_data = read_toml()

    new_pyproject: dict[str, Any] = {
        "project": {},
        "build-system": {"requires": ["hatchling"], "build-backend": "hatchling.build"},
    }

    if "tool" in pyproject_data and "poetry" in pyproject_data["tool"]:
        poetry_data = pyproject_data["tool"]["poetry"]
        new_pyproject["project"]["name"] = poetry_data.get("name")
        new_pyproject["project"]["version"] = poetry_data.get("version")
        new_pyproject["project"]["description"] = poetry_data.get("description")
        new_pyproject["project"]["authors"] = [
            {
                "name": author.split("<")[0].strip(),
                "email": author.split("<")[1].strip(">").strip(),
            }
            for author in poetry_data.get("authors", [])
        ]
        python_constraint = poetry_data.get("python")
        if isinstance(python_constraint, str) and python_constraint.strip():
            requires_python = parse_version(python_constraint)
            if requires_python:
                new_pyproject["project"]["requires-python"] = requires_python
    else:
        new_pyproject["project"] = pyproject_data.get("project", {})
        new_pyproject["tool"] = pyproject_data.get("tool", {})

    if "dependencies" in new_pyproject["project"]:
        pass
    elif poetry_data and "dependencies" in poetry_data:
        new_pyproject["project"]["dependencies"] = []
        for dep, version in poetry_data["dependencies"].items():
            if dep == "python":
                constraint = (
                    version.get("version") if isinstance(version, dict) else version
                )
                if isinstance(constraint, str):
                    requires_python = parse_version(constraint)
                    if requires_python:
                        new_pyproject["project"]["requires-python"] = requires_python
                continue
            if isinstance(version, dict):
                extras = ",".join(version.get("extras", []))
                new_dep = f"{dep}[{extras}]" if extras else dep
                if "version" in version:
                    new_dep += parse_version(version["version"])
                markers = version.get("markers")
                if markers:
                    new_dep += f"; {markers}"
            else:
                new_dep = f"{dep}{parse_version(version)}"
            new_pyproject["project"]["dependencies"].append(new_dep)

    if poetry_data and "scripts" in poetry_data:
        new_pyproject["project"]["scripts"] = poetry_data["scripts"]
    elif pyproject_data.get("project", {}) and "scripts" in pyproject_data["project"]:
        new_pyproject["project"]["scripts"] = pyproject_data["project"]["scripts"]
    else:
        new_pyproject["project"]["scripts"] = {}

    if (
        "run_crew" not in new_pyproject["project"]["scripts"]
        and len(new_pyproject["project"]["scripts"]) > 0
    ):
        existing_scripts = new_pyproject["project"]["scripts"]
        module_name = next(
            (value.split(".")[0] for value in existing_scripts.values() if "." in value)
        )

        new_pyproject["project"]["scripts"]["run_crew"] = f"{module_name}.main:run"

    if poetry_data and "extras" in poetry_data:
        new_pyproject["project"]["optional-dependencies"] = poetry_data["extras"]

    backup_file = "pyproject-old.toml"
    shutil.copy2(input_file, backup_file)

    lock_file = "poetry.lock"
    lock_backup = "poetry-old.lock"
    if os.path.exists(lock_file):
        os.replace(lock_file, lock_backup)
    else:
        pass

    with open(output_file, "wb") as f:
        tomli_w.dump(new_pyproject, f)


def _numeric_components(version: str) -> list[int]:
    """Leading dotted-numeric components of ``version`` (``1.2.3rc1`` -> [1, 2, 3])."""
    match = re.match(r"\d+(?:\.\d+)*", version)
    if not match:
        return []
    return [int(part) for part in match.group(0).split(".")]


def _upper_bound(components: list[int], index: int) -> str:
    """``components`` with ``index`` bumped and the rest zeroed, padded to 3 parts."""
    bound = components[: index + 1]
    bound[index] += 1
    bound.extend([0] * (3 - len(bound)))
    return ".".join(str(part) for part in bound)


def _caret_specifier(version: str) -> str:
    """Poetry ``^`` constraint as a PEP 508 specifier set, keeping the upper bound."""
    components = _numeric_components(version)
    if not components:
        return f">={version}"
    # Poetry bumps the leftmost non-zero component; an all-zero constraint
    # bumps its last specified component (^0.0 -> <0.1.0, ^0 -> <1.0.0).
    index = next(
        (i for i, part in enumerate(components) if part != 0),
        len(components) - 1,
    )
    return f">={version},<{_upper_bound(components, index)}"


def _tilde_specifier(version: str) -> str:
    """Poetry ``~`` constraint as a PEP 508 specifier set, keeping the upper bound."""
    components = _numeric_components(version)
    if not components:
        return f">={version}"
    # ~1.2.3 and ~1.2 allow patch-level changes; ~1 allows minor-level ones.
    index = 1 if len(components) > 1 else 0
    return f">={version},<{_upper_bound(components, index)}"


def parse_version(version: str) -> str:
    """Convert a Poetry version constraint to a PEP 508 specifier set.

    Poetry's caret, tilde, wildcard, star, and bare-version forms are not
    valid PEP 508 (``requests~2.31.0``, ``click8.1.*``, ``rich*``), and a bare
    version glued to the package name (``pydantic2.11.0``) even parses as a
    different package, so each comma-separated part is translated. Already
    PEP 508 parts (``>=``, ``!=``, ``~=``, ...) pass through unchanged, and
    ``*`` becomes no specifier at all.
    """
    specifiers = []
    for part in version.split(","):
        part = part.strip()
        if not part or part == "*":
            continue
        if part.startswith("^"):
            specifiers.append(_caret_specifier(part[1:].strip()))
        elif part.startswith("~") and not part.startswith("~="):
            specifiers.append(_tilde_specifier(part[1:].strip()))
        elif part.endswith(".*"):
            specifiers.append(f"=={part}")
        elif re.match(r"^(===|==|!=|<=|>=|<|>|~=)", part):
            specifiers.append(part)
        elif re.match(r"^\d", part):
            specifiers.append(f"=={part}")
        else:
            specifiers.append(part)
    return ",".join(specifiers)

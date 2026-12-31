from __future__ import annotations

from collections.abc import Iterable, Mapping
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Literal

import click
from crewai_core.project import (
    get_project_description as get_project_description,
    get_project_name as get_project_name,
    get_project_version as get_project_version,
    parse_toml as parse_toml,
    read_toml as read_toml,
)
from crewai_core.tool_credentials import (
    build_env_with_all_tool_credentials as build_env_with_all_tool_credentials,
    build_env_with_tool_repository_credentials as build_env_with_tool_repository_credentials,
)
from rich.console import Console

from crewai_cli.constants import required_key_names
from crewai_cli.version import get_crewai_tools_dependency


__all__ = [
    "build_env_with_all_tool_credentials",
    "build_env_with_tool_repository_credentials",
    "copy_assistant_imports",
    "copy_assistant_instructions",
    "copy_template",
    "echo_missing_keys",
    "enable_prompt_line_editing",
    "fetch_and_json_env_file",
    "get_or_create_project_id",
    "get_project_description",
    "get_project_id",
    "get_project_name",
    "get_project_version",
    "is_dmn_mode_enabled",
    "load_env_vars",
    "missing_provider_keys",
    "normalize_package_name",
    "parse_toml",
    "read_toml",
    "render_template",
    "tree_copy",
    "tree_find_and_replace",
    "warn_deprecated",
    "write_env_file",
]


def warn_deprecated(
    *,
    kind: Literal["command", "flag"],
    old: str,
    new: str,
) -> None:
    """Print a yellow deprecation warning for a legacy CLI command or flag."""
    label = "command" if kind == "command" else "flag"
    click.secho(
        f"Warning: The {label} '{old}' is deprecated. Use '{new}' instead.",
        fg="yellow",
    )


# run_crew's JSON runner loads this module inside the project's environment, whose
# crewai-core may predate these functions (added in 1.15.11), so import on call.
# Remove once the runner stops loading this CLI against a project's own crewai-core.
def get_or_create_project_id(
    pyproject_path: str | Path | None = None,
) -> str | None:
    """Return the project's id, minting and persisting one if absent."""
    from crewai_core.project import get_or_create_project_id as _get_or_create

    if pyproject_path is None:
        # No argument, so an older crewai-core falls back to its own default.
        return _get_or_create()
    return _get_or_create(pyproject_path)


def get_project_id(pyproject_path: str | Path | None = None) -> str | None:
    """Return ``[tool.crewai].project_id`` if the project has one."""
    from crewai_core.project import get_project_id as _get_project_id

    if pyproject_path is None:
        # No argument, so an older crewai-core falls back to its own default.
        return _get_project_id()
    return _get_project_id(pyproject_path)


console = Console()
_TEMPLATE_TOKEN_RE = re.compile(r"{{([a-zA-Z_][a-zA-Z0-9_]*)}}")


def normalize_package_name(project_name: str) -> str:
    """Normalize a project name into its scaffolded Python package name."""
    folder = project_name.replace(" ", "_").replace("-", "_").lower()
    return re.sub(r"[^a-zA-Z0-9_]", "", folder)


def is_dmn_mode_enabled() -> bool:
    """Return True when the enterprise non-interactive mode is enabled."""
    value = os.environ.get("CREWAI_DMN")
    if value is None:
        return False
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


def enable_prompt_line_editing() -> None:
    """Enable cursor movement/history editing for Click text prompts when available."""
    try:
        import readline
    except ImportError:
        return

    try:
        readline.parse_and_bind("set editing-mode emacs")
    except Exception:  # pragma: no cover - readline backends vary by platform
        return


_TEMPLATES_DIR = Path(__file__).parent / "templates"


def copy_assistant_imports(destination: Path) -> None:
    """Copy assistant instruction files that import ``AGENTS.md``."""
    for name in ("CLAUDE.md", "CURSOR.md", "GEMINI.md"):
        shutil.copy2(_TEMPLATES_DIR / name, destination / name)


# Lines that open and close guidance only a crew or flow project can follow —
# `crewai eval` grades a traced `crewai run`, which a tool project has none of.
EVALUATION_START = "<!-- crewai-eval:start -->"
EVALUATION_END = "<!-- crewai-eval:end -->"


def _assistant_instructions(text: str, *, evaluation: bool) -> str:
    """AGENTS.md with its evaluation blocks kept (markers dropped) or removed."""
    lines: list[str] = []
    inside = False
    for line in text.splitlines(keepends=True):
        marker = line.strip()
        if marker == EVALUATION_START:
            inside = True
        elif marker == EVALUATION_END:
            inside = False
        elif evaluation or not inside:
            lines.append(line)
    return "".join(lines)


def copy_assistant_instructions(destination: Path, *, evaluation: bool = True) -> None:
    """Copy ``AGENTS.md`` and the files that import it into a project.

    EVALUATION: keep the `crewai eval` guidance — True for crew and flow
    projects, False for a tool project, which has no run to evaluate.
    """
    text = (_TEMPLATES_DIR / "AGENTS.md").read_text(encoding="utf-8")
    (destination / "AGENTS.md").write_text(
        _assistant_instructions(text, evaluation=evaluation), encoding="utf-8"
    )
    copy_assistant_imports(destination)


def copy_template(
    src: Path,
    dst: Path,
    name: str,
    class_name: str,
    folder_name: str,
    extras: Iterable[str] = (),
) -> None:
    """Copy a file from src to dst; ``extras`` go into its crewai dependency."""
    content = render_template(
        src,
        {
            "name": name,
            "crew_name": class_name,
            "folder_name": folder_name,
            "crewai_tools_dependency": get_crewai_tools_dependency(extras=extras),
        },
    )

    with open(dst, "w") as file:
        file.write(content)

    click.secho(f"  - Created {dst}", fg="green")


def render_template(src: Path, replacements: Mapping[str, str]) -> str:
    """Render a template file using ``{{placeholder}}`` replacements."""
    content = src.read_text(encoding="utf-8")
    return _TEMPLATE_TOKEN_RE.sub(
        lambda match: replacements.get(match.group(1), match.group(0)),
        content,
    )


def _parse_env_line(line: str) -> tuple[str, str] | None:
    """Parse one ``.env`` line into a ``(key, value)`` pair, or ``None``.

    Blank lines, comments (including commented-out assignments), and lines
    without ``=`` carry no variable. A leading ``export`` and whitespace
    around the key/value are shell syntax, not part of the name or value.
    An explicitly empty value (``KEY=``) is still a set variable.
    Matching single or double quotes around the value are syntax, not
    part of it — ``crewai run`` loads the same file through
    python-dotenv, which drops them, so keeping them here would push
    literal quotes to deploy/create flows.
    """
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("export") and stripped[6:7].isspace():
        stripped = stripped[6:].lstrip()
    key, separator, value = stripped.partition("=")
    key = key.strip()
    if not separator or not key:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return key, value


def fetch_and_json_env_file(env_file_path: str = ".env") -> dict[str, Any]:
    """Fetch the environment variables from a .env file and return them as a dictionary."""
    try:
        with open(env_file_path, "r", encoding="utf-8") as f:
            env_content = f.read()

        env_dict = {}
        for line in env_content.splitlines():
            parsed = _parse_env_line(line)
            if parsed is not None:
                key, value = parsed
                env_dict[key] = value

        return env_dict

    except FileNotFoundError:
        console.print(f"Error: {env_file_path} not found.", style="bold red")
    except Exception as e:
        console.print(f"Error reading the .env file: {e}", style="bold red")

    return {}


def tree_copy(source: Path, destination: Path) -> None:
    """Copies the entire directory structure from the source to the destination."""
    for item in os.listdir(source):
        source_item = os.path.join(source, item)
        destination_item = os.path.join(destination, item)
        if os.path.isdir(source_item):
            shutil.copytree(source_item, destination_item)
        else:
            shutil.copy2(source_item, destination_item)


def tree_find_and_replace(directory: Path, find: str, replace: str) -> None:
    """Recursively searches through a directory, replacing a target string in
    both file contents and filenames with a specified replacement string.
    """
    for path, dirs, files in os.walk(os.path.abspath(directory), topdown=False):
        for filename in files:
            filepath = os.path.join(path, filename)

            with open(filepath, "r", encoding="utf-8", errors="ignore") as file:
                contents = file.read()
            with open(filepath, "w") as file:
                file.write(contents.replace(find, replace))

            if find in filename:
                new_filename = filename.replace(find, replace)
                new_filepath = os.path.join(path, new_filename)
                os.rename(filepath, new_filepath)

        for dirname in dirs:
            if find in dirname:
                new_dirname = dirname.replace(find, replace)
                new_dirpath = os.path.join(path, new_dirname)
                old_dirpath = os.path.join(path, dirname)
                os.rename(old_dirpath, new_dirpath)


def load_env_vars(folder_path: Path) -> dict[str, Any]:
    """Loads environment variables from a .env file in the specified folder path."""
    env_file_path = folder_path / ".env"
    env_vars = {}
    if env_file_path.exists():
        with open(env_file_path, "r", encoding="utf-8") as file:
            for line in file:
                parsed = _parse_env_line(line)
                if parsed is not None:
                    key, value = parsed
                    env_vars[key] = value
    return env_vars


def write_env_file(folder_path: Path, env_vars: dict[str, Any]) -> None:
    """Writes environment variables to a gitignored .env file for local use.

    The file holds API keys, so it is written owner-only, an existing one is
    made owner-only, and a symlink in its place is never written through.

    Raises:
        click.ClickException: ``.env`` is a symlink.
    """
    env_file_path = folder_path / ".env"
    if env_file_path.is_symlink():
        raise click.ClickException(
            f"Not writing API keys to {env_file_path}: it is a symlink."
        )
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(env_file_path, flags, 0o600), "w", encoding="utf-8") as file:
        if sys.platform != "win32":
            # os.open's mode applies only when it creates the file.
            os.fchmod(file.fileno(), 0o600)
        for key, value in env_vars.items():
            # codeql[py/clear-text-storage-sensitive-data]
            file.write(f"{key.upper()}={value}\n")


def missing_provider_keys(provider: str, env_vars: Mapping[str, object]) -> list[str]:
    """Return the names ``provider`` needs that neither ``env_vars`` nor the
    environment sets. Entries with a runtime default are not needed."""
    saved = {key.upper() for key, value in env_vars.items() if value}
    return [
        name
        for name in required_key_names(provider)
        if name not in saved and not os.environ.get(name)
    ]


def echo_missing_keys(folder_path: Path, key_names: list[str]) -> None:
    """Print the ``.env`` lines to add before ``crewai run``, one per missing key."""
    if len(key_names) == 1:
        heading = "API key not saved. Add this line"
    else:
        heading = "API keys not saved. Add these lines"
    click.secho(
        f"  {heading} to {folder_path / '.env'} before `crewai run`:", fg="yellow"
    )
    for name in key_names:
        click.echo(f"    {name}=<your key>")

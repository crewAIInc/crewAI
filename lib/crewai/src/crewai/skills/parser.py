"""SKILL.md file parsing for the Agent Skills standard.

Parses YAML frontmatter and markdown body from SKILL.md files,
and provides progressive loading functions for skill data.
"""

from __future__ import annotations

import logging
from pathlib import Path
import re
from typing import Any, Final

import yaml

from crewai.skills.models import (
    INSTRUCTIONS,
    METADATA,
    RESOURCES,
    ResourceDirName,
    Skill,
    SkillFrontmatter,
)
from crewai.skills.validation import validate_directory_name


_logger = logging.getLogger(__name__)


SKILL_FILENAME: Final[str] = "SKILL.md"
_CLOSING_DELIMITER: Final[re.Pattern[str]] = re.compile(r"\r?\n---[ \t]*(?:\r?\n|$)")
_MAX_BODY_CHARS: Final[int] = 50_000


class SkillParseError(ValueError):
    """Error raised when SKILL.md parsing fails."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that refuses duplicate mapping keys.

    Plain ``yaml.safe_load`` keeps the last value of a duplicated key and
    silently drops the first, so a SKILL.md declaring ``name:`` (or
    ``allowed-tools:``) twice would load with whichever value came last —
    not necessarily the one a reviewer read.
    """

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> Any:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue  # `<<` merge key, expanded by the base loader
            key = self.construct_object(key_node, deep=deep)
            try:
                duplicate = key in seen
            except TypeError:
                continue  # unhashable key: let the base loader report it
            if duplicate:
                raise SkillParseError(
                    f"Duplicate key {key!r} in SKILL.md frontmatter"
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def parse_frontmatter(content: str) -> tuple[dict[str, Any], str]:
    """Split SKILL.md content into frontmatter dict and body text.

    Args:
        content: Raw SKILL.md file content.

    Returns:
        Tuple of (frontmatter dict, body text).

    Raises:
        SkillParseError: If frontmatter delimiters are missing or YAML is invalid.
    """
    # Tolerate a UTF-8 BOM, as written by some Windows editors.
    content = content.removeprefix("\ufeff")
    if not content.startswith("---"):
        msg = "SKILL.md must start with '---' frontmatter delimiter"
        raise SkillParseError(msg)

    match = _CLOSING_DELIMITER.search(content, pos=3)
    if match is None:
        msg = "SKILL.md missing closing '---' frontmatter delimiter"
        raise SkillParseError(msg)

    yaml_content = content[3 : match.start()].strip()
    body = content[match.end() :].strip()

    try:
        frontmatter = yaml.load(yaml_content, Loader=_UniqueKeyLoader)  # noqa: S506 - SafeLoader subclass
    except SkillParseError:
        raise
    except yaml.YAMLError as e:
        msg = f"Invalid YAML in frontmatter: {e}"
        raise SkillParseError(msg) from e

    if not isinstance(frontmatter, dict):
        msg = "Frontmatter must be a YAML mapping"
        raise SkillParseError(msg)

    return frontmatter, body


def parse_skill_md(path: Path) -> tuple[SkillFrontmatter, str]:
    """Read and parse a SKILL.md file.

    Args:
        path: Path to the SKILL.md file.

    Returns:
        Tuple of (SkillFrontmatter, body text).

    Raises:
        FileNotFoundError: If the file does not exist.
        SkillParseError: If parsing fails.
    """
    content = path.read_text(encoding="utf-8")
    frontmatter_dict, body = parse_frontmatter(content)
    frontmatter = SkillFrontmatter(**frontmatter_dict)
    return frontmatter, body


def load_skill_metadata(skill_dir: Path) -> Skill:
    """Load a skill at METADATA disclosure level.

    Parses SKILL.md frontmatter only and validates directory name.

    Args:
        skill_dir: Path to the skill directory.

    Returns:
        Skill instance at METADATA level.

    Raises:
        FileNotFoundError: If SKILL.md is missing.
        SkillParseError: If parsing fails.
        ValueError: If directory name doesn't match skill name.
    """
    skill_md_path = skill_dir / SKILL_FILENAME
    frontmatter, body = parse_skill_md(skill_md_path)
    validate_directory_name(skill_dir, frontmatter.name)
    if len(body) > _MAX_BODY_CHARS:
        _logger.warning(
            "SKILL.md body for '%s' is %d chars (threshold: %d). "
            "Large bodies may consume significant context window when injected into prompts.",
            frontmatter.name,
            len(body),
            _MAX_BODY_CHARS,
        )
    return Skill(
        frontmatter=frontmatter,
        path=skill_dir,
        disclosure_level=METADATA,
    )


def load_skill_instructions(skill: Skill) -> Skill:
    """Promote a skill to INSTRUCTIONS disclosure level.

    Reads the full SKILL.md body text.

    Args:
        skill: Skill at METADATA level.

    Returns:
        New Skill instance at INSTRUCTIONS level.
    """
    if skill.disclosure_level >= INSTRUCTIONS:
        return skill

    skill_md_path = skill.path / SKILL_FILENAME
    _, body = parse_skill_md(skill_md_path)
    if len(body) > _MAX_BODY_CHARS:
        _logger.warning(
            "SKILL.md body for '%s' is %d chars (threshold: %d). "
            "Large bodies may consume significant context window when injected into prompts.",
            skill.name,
            len(body),
            _MAX_BODY_CHARS,
        )
    return skill.with_disclosure_level(
        level=INSTRUCTIONS,
        instructions=body,
    )


def is_skill_file(skill: Skill, path: Path) -> bool:
    """Whether *path* is a file an agent may read as part of *skill*.

    Links that lead outside the skill's folder and hidden files (``.env``,
    ``.git/``, ``.gitkeep``) are not.
    """
    root, target = skill.path.resolve(), path.resolve()
    return (
        target.is_relative_to(root)
        and target.is_file()
        and not any(part.startswith(".") for part in target.relative_to(root).parts)
    )


def load_skill_resources(skill: Skill) -> Skill:
    """Promote a skill to RESOURCES disclosure level.

    Catalogs available resource directories (scripts, references, assets).

    Args:
        skill: Skill at any level.

    Returns:
        New Skill instance at RESOURCES level.
    """
    if skill.disclosure_level >= RESOURCES:
        return skill

    if skill.disclosure_level < INSTRUCTIONS:
        skill = load_skill_instructions(skill)

    resource_dirs: list[tuple[ResourceDirName, Path]] = [
        ("scripts", skill.scripts_dir),
        ("references", skill.references_dir),
        ("assets", skill.assets_dir),
    ]
    resource_files: dict[ResourceDirName, list[str]] = {}
    for dir_name, resource_dir in resource_dirs:
        # An inline skill's path is ".", the working directory, not a skill folder.
        if skill.path != Path(".") and resource_dir.is_dir():
            resource_files[dir_name] = sorted(
                str(f.relative_to(resource_dir))
                for f in resource_dir.rglob("*")
                if is_skill_file(skill, f)
            )

    return skill.with_disclosure_level(
        level=RESOURCES,
        instructions=skill.instructions,
        resource_files=resource_files,
    )

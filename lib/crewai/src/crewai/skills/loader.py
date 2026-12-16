"""Filesystem discovery and progressive loading for Agent Skills.

Provides functions to discover skills in directories, activate them
for agent use, and format skill context for prompt injection.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import html
from itertools import accumulate
import logging
from pathlib import Path
import re
from typing import TYPE_CHECKING, Final

from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.skill_events import (
    SkillActivatedEvent,
    SkillDiscoveryCompletedEvent,
    SkillDiscoveryStartedEvent,
    SkillLoadFailedEvent,
    SkillLoadedEvent,
)
from crewai.skills.models import (
    INSTRUCTIONS,
    RESOURCES,
    Skill,
    SkillFrontmatter,
)
from crewai.skills.parser import (
    SKILL_FILENAME,
    load_skill_instructions,
    load_skill_metadata,
    load_skill_resources,
    parse_frontmatter,
)


if TYPE_CHECKING:
    from crewai.agents.agent_builder.base_agent import BaseAgent

_logger = logging.getLogger(__name__)

# File names listed per resource directory. An always-on skill's list is in every
# prompt, so a bundled dependency tree must not flood it.
_MAX_LISTED_CHARS: Final[int] = 4_000

_SKILL_FRAMING_TAGS = ("skill", "skills", "available_skills")
_SKILL_TAG_ALTS = "|".join(re.escape(tag) for tag in _SKILL_FRAMING_TAGS)
_SKILL_CLOSING_TAG_RE = re.compile(rf"<\s*/\s*(?:{_SKILL_TAG_ALTS})\s*>", re.IGNORECASE)
_SKILL_OPENING_TAG_RE = re.compile(
    rf"<\s*(?:{_SKILL_TAG_ALTS})(?:\s+[^<>]*?|\s*/?)>",
    re.IGNORECASE | re.DOTALL,
)
_SKILL_UNCLOSED_TAG_RE = re.compile(
    rf"<\s*/\s*(?:{_SKILL_TAG_ALTS})(?=[\s/>]|$)",
    re.IGNORECASE,
)


def _escape_skill_framing_tags(text: str) -> str:
    """Neutralize <skill>, <skills>, and <available_skills> framing tags."""
    if "<" not in text:
        return text
    escaped = _SKILL_CLOSING_TAG_RE.sub(
        lambda m: m.group(0).replace("<", "&lt;").replace(">", "&gt;"),
        text,
    )
    escaped = _SKILL_OPENING_TAG_RE.sub(
        lambda m: m.group(0).replace("<", "&lt;").replace(">", "&gt;"),
        escaped,
    )
    return _SKILL_UNCLOSED_TAG_RE.sub(
        lambda m: m.group(0).replace("<", "&lt;"),
        escaped,
    )


def discover_skills(
    search_path: Path,
    source: BaseAgent | None = None,
) -> list[Skill]:
    """Scan a directory for skill directories containing SKILL.md.

    Loads each discovered skill at METADATA disclosure level.

    Args:
        search_path: Directory to scan for skill subdirectories.
        source: Optional event source (agent or crew) for event emission.

    Returns:
        List of Skill instances at METADATA level.
    """
    if not search_path.is_dir():
        msg = f"Skill search path does not exist or is not a directory: {search_path}"
        raise FileNotFoundError(msg)

    skills: list[Skill] = []

    if source is not None:
        crewai_event_bus.emit(
            source,
            event=SkillDiscoveryStartedEvent(
                from_agent=source,
                search_path=search_path,
            ),
        )

    for child in sorted(search_path.iterdir()):
        if not child.is_dir():
            continue
        skill_md = child / SKILL_FILENAME
        if not skill_md.is_file():
            continue
        try:
            skill = load_skill_metadata(child)
            skills.append(skill)
            if source is not None:
                crewai_event_bus.emit(
                    source,
                    event=SkillLoadedEvent(
                        from_agent=source,
                        skill_name=skill.name,
                        skill_path=skill.path,
                        disclosure_level=skill.disclosure_level,
                    ),
                )
        except Exception as e:
            _logger.warning("Failed to load skill from %s: %s", child, e)
            if source is not None:
                crewai_event_bus.emit(
                    source,
                    event=SkillLoadFailedEvent(
                        from_agent=source,
                        skill_name=child.name,
                        skill_path=child,
                        error=str(e),
                    ),
                )

    if source is not None:
        crewai_event_bus.emit(
            source,
            event=SkillDiscoveryCompletedEvent(
                from_agent=source,
                search_path=search_path,
                skills_found=len(skills),
                skill_names=[s.name for s in skills],
            ),
        )

    return skills


def activate_skill(
    skill: Skill,
    source: BaseAgent | None = None,
) -> Skill:
    """Promote a skill to INSTRUCTIONS disclosure level.

    Idempotent: returns the skill unchanged if already at or above INSTRUCTIONS.

    Args:
        skill: Skill to activate.
        source: Optional event source for event emission.

    Returns:
        Skill at INSTRUCTIONS level or higher.
    """
    if skill.disclosure_level >= INSTRUCTIONS:
        return skill

    activated = load_skill_instructions(skill)

    if source is not None:
        crewai_event_bus.emit(
            source,
            event=SkillActivatedEvent(
                from_agent=source,
                skill_name=activated.name,
                skill_path=activated.path,
                disclosure_level=activated.disclosure_level,
            ),
        )

    return activated


def load_skill(
    skill: Path | Skill | str,
    source: BaseAgent | None = None,
    *,
    activate: bool = True,
) -> list[Skill]:
    """Load one skill input into Skill objects.

    Accepts a pre-loaded Skill object, skill search path, inline SKILL.md
    string, or '@org/name' registry reference. Path inputs can expand to many
    skills. Pre-loaded Skill objects keep their disclosure level. Path and
    registry inputs are activated by default; callers performing runtime
    progressive disclosure can leave them at metadata level.

    Args:
        skill: Skill input to resolve.
        source: Optional event source for event emission.
        activate: Whether discovered path and registry skills should load their
            full instructions immediately.

    Returns:
        Resolved Skill objects.
    """
    if isinstance(skill, Skill):
        return [skill]
    if isinstance(skill, Path):
        discovered = discover_skills(skill, source=source)
        if not activate:
            return discovered
        return [activate_skill(s, source=source) for s in discovered]
    if isinstance(skill, str) and skill.startswith("@"):
        from crewai.skills.registry import resolve_registry_ref

        if activate:
            return [resolve_registry_ref(skill, source=source)]
        return [resolve_registry_ref(skill, source=source, activate=False)]
    if isinstance(skill, str) and skill.lstrip().startswith(("---\n", "---\r\n")):
        frontmatter_dict, body = parse_frontmatter(skill.strip())
        return [
            Skill(
                frontmatter=SkillFrontmatter(**frontmatter_dict),
                instructions=body,
                path=Path("."),
                disclosure_level=INSTRUCTIONS,
            )
        ]
    if isinstance(skill, str):
        discovered = discover_skills(Path(skill), source=source)
        if not activate:
            return discovered
        return [activate_skill(s, source=source) for s in discovered]

    msg = f"Unsupported skill input: {skill!r}"
    raise TypeError(msg)


def load_skills(
    skills: Iterable[Path | Skill | str],
    source: BaseAgent | None = None,
    *,
    activate: bool = True,
) -> list[Skill]:
    """Load skill inputs into de-duplicated Skill objects.

    Preserves first-seen order when multiple inputs resolve to the same skill
    name. Registry refs are scoped by org so different orgs can publish skills
    that share a frontmatter name.

    Args:
        skills: Skill inputs to resolve.
        source: Optional event source for event emission.
        activate: Whether discovered path and registry skills should load their
            full instructions immediately.

    Returns:
        De-duplicated Skill objects.
    """
    loaded: dict[str, Skill] = {}
    for skill_input in skills:
        for skill in load_skill(skill_input, source=source, activate=activate):
            dedup_key = skill.name
            if isinstance(skill_input, str) and skill_input.startswith("@"):
                from crewai.skills.registry import parse_registry_ref

                org, _ = parse_registry_ref(skill_input)
                dedup_key = f"{org}/{skill.name}"
            if dedup_key not in loaded:
                loaded[dedup_key] = skill
    return list(loaded.values())


def build_skill_catalog(skills: Iterable[Skill]) -> dict[str, Skill]:
    """Label the skills an execution can still load something from.

    These are the metadata-only skills, whose instructions are not in the
    prompt, and the always-on skills with files the model can read.

    Skills resolved from different orgs or search paths can share a frontmatter
    name. Colliding names are qualified by their parent directory — the org for
    registry skills — so the catalog can address each of them individually.

    Args:
        skills: Skills to catalog. Always-on skills with no files are skipped:
            their instructions, rendered on every execution, are all they have.

    Returns:
        Catalog labels mapped to their skill, in first-seen order.
    """
    pending = [
        skill
        for skill in skills
        if skill.disclosure_level < INSTRUCTIONS
        or any((skill.resource_files or {}).values())
    ]
    ambiguous = {
        name
        for name, count in Counter(skill.name for skill in pending).items()
        if count > 1
    }

    catalog: dict[str, Skill] = {}
    for skill in pending:
        label = (
            f"{skill.path.parent.name}/{skill.name}"
            if skill.name in ambiguous
            else skill.name
        )
        qualified, attempt = label, 2
        while label in catalog:
            label = f"{qualified}-{attempt}"
            attempt += 1
        catalog[label] = skill
    return catalog


def list_always_on_files(skill: Skill, source: BaseAgent | None = None) -> Skill:
    """Promote an always-on skill that has files, so the agent can read them.

    Args:
        skill: Skill at any level.
        source: Optional event source for event emission.

    Returns:
        Skill at RESOURCES level, or the skill unchanged when it is
        metadata-only, has no instructions, or has no readable files. A
        folder that can't be read is logged and emits a SkillLoadFailedEvent;
        the skill's instructions still work without it.
    """
    if skill.disclosure_level != INSTRUCTIONS or not skill.instructions:
        return skill
    try:
        listed = load_resources(skill)
    except OSError as e:
        _logger.warning(
            "Can't list the files of skill '%s' at %s: %s", skill.name, skill.path, e
        )
        if source is not None:
            crewai_event_bus.emit(
                source,
                event=SkillLoadFailedEvent(
                    from_agent=source,
                    skill_name=skill.name,
                    skill_path=skill.path,
                    error=f"Can't list the skill's files: {e}",
                ),
            )
        return skill
    return listed if any((listed.resource_files or {}).values()) else skill


def load_resources(skill: Skill) -> Skill:
    """Promote a skill to RESOURCES disclosure level.

    Args:
        skill: Skill to promote.

    Returns:
        Skill at RESOURCES level.
    """
    return load_skill_resources(skill)


def _format_file_list(files: list[str]) -> str:
    """Join file names up to the listing cap, saying how many were left out."""
    ends = accumulate(len(file) + 2 for file in files)
    shown = [f for f, end in zip(files, ends, strict=True) if end <= _MAX_LISTED_CHARS]
    if len(shown) == len(files):
        return ", ".join(files)
    return f"{', '.join(shown)} ({len(files) - len(shown)} more files not listed)"


def format_skill_context(skill: Skill, *, label: str | None = None) -> str:
    """Format skill information for agent prompt injection.

    At METADATA level: returns name and description only.
    At INSTRUCTIONS level or above: returns full SKILL.md body.

    Output is wrapped in <skill name="..."> XML tags so the block can serve
    as a stable cache anchor when injected into the system prompt.

    Args:
        skill: The skill to format.
        label: Name to render in place of the skill's own, used when a catalog
            has qualified skills that share a frontmatter name.

    Returns:
        Formatted skill context string.
    """
    name = html.escape(label or skill.name, quote=True)
    description = _escape_skill_framing_tags(skill.description)
    if skill.disclosure_level >= INSTRUCTIONS and skill.instructions:
        instructions = _escape_skill_framing_tags(skill.instructions)
        parts = [
            f'<skill name="{name}">',
            description,
            "",
            instructions,
        ]
        if skill.disclosure_level >= RESOURCES and skill.resource_files:
            parts.append("")
            parts.append("### Available Resources")
            for dir_name, files in sorted(skill.resource_files.items()):
                if files:
                    safe_dir = _escape_skill_framing_tags(dir_name)
                    safe_files = [_escape_skill_framing_tags(f) for f in files]
                    parts.append(f"- **{safe_dir}/**: {_format_file_list(safe_files)}")
        parts.append("</skill>")
        return "\n".join(parts)
    return f'<skill name="{name}">\n{description}\n</skill>'

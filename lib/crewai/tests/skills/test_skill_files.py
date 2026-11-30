"""Tests for reading a skill's reference files through the skill loader.

Run this focused test file with:

    uv run pytest lib/crewai/tests/skills/test_skill_files.py -q
"""

from __future__ import annotations

import base64
from io import BytesIO
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

import pytest

from crewai import Agent
from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.skill_events import SkillUsedEvent
from crewai.llms.base_llm import BaseLLM
from crewai.skills.cache import SkillCacheManager
from crewai.skills.models import RESOURCES
from crewai.skills.parser import load_skill_metadata
from crewai.skills.registry import resolve_registry_ref
from crewai.skills.tool import _MAX_FILE_BYTES, LoadSkillTool, create_skill_loader_tool


SKILL_MD = (
    "---\nname: pricing-estimator\n"
    "description: Estimate prices from the rate card.\n---\n"
    "PRICING_INSTRUCTIONS: read references/rates.md before quoting."
)
RATES = "| plan | price |\n| --- | --- |\n| gold | 42.50 EUR |\n"


def _write_skill(parent: Path) -> Path:
    skill_dir = parent / "pricing-estimator"
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(SKILL_MD, encoding="utf-8")
    (skill_dir / "references" / "rates.md").write_text(RATES, encoding="utf-8")
    return skill_dir


def _loader_for(skill_dir: Path) -> LoadSkillTool:
    loader = create_skill_loader_tool([load_skill_metadata(skill_dir)])
    assert loader is not None
    return loader


@pytest.fixture
def skill_dir(tmp_path: Path) -> Path:
    return _write_skill(tmp_path / "skills")


@pytest.fixture
def loader(skill_dir: Path) -> LoadSkillTool:
    return _loader_for(skill_dir)


def test_loading_a_skill_lists_its_files_after_the_instructions(
    loader: LoadSkillTool,
) -> None:
    context = loader.run(skill_name="pricing-estimator")

    assert "PRICING_INSTRUCTIONS" in context
    assert "### Available Resources\n- **references/**: rates.md" in context
    assert context.index("PRICING_INSTRUCTIONS") < context.index("rates.md")


def test_an_empty_file_argument_loads_the_instructions(
    loader: LoadSkillTool,
) -> None:
    context = loader.run(skill_name="pricing-estimator", file="")

    assert "PRICING_INSTRUCTIONS" in context
    assert "- **references/**: rates.md" in context


def test_the_file_argument_returns_that_files_text_only(
    loader: LoadSkillTool,
) -> None:
    assert loader.run(skill_name="pricing-estimator", file="references/rates.md") == RATES


def test_the_file_argument_is_described_to_the_model(loader: LoadSkillTool) -> None:
    schema = loader.args_schema.model_json_schema()

    assert schema["required"] == ["skill_name"]
    assert "references/rates.md" in schema["properties"]["file"]["description"]
    assert "`file`" in loader.description


def test_a_parent_directory_path_is_refused(
    loader: LoadSkillTool, skill_dir: Path
) -> None:
    (skill_dir.parent / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")

    result = loader.run(skill_name="pricing-estimator", file="../secret.txt")

    assert result == (
        "File '../secret.txt' is outside skill 'pricing-estimator'; "
        "only its own files can be read."
    )


def test_a_path_that_climbs_out_and_back_in_is_still_read(
    loader: LoadSkillTool,
) -> None:
    result = loader.run(
        skill_name="pricing-estimator",
        file="references/../references/rates.md",
    )

    assert result == RATES


def test_an_absolute_path_is_refused(loader: LoadSkillTool, tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")

    result = loader.run(skill_name="pricing-estimator", file=str(outside))

    assert "TOP_SECRET" not in result
    assert result == (
        f"File {str(outside)!r} is outside skill 'pricing-estimator'; "
        "only its own files can be read."
    )


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_a_symlink_that_leads_outside_the_skill_is_refused(
    loader: LoadSkillTool, skill_dir: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")
    (skill_dir / "references" / "leak.md").symlink_to(outside)

    result = loader.run(skill_name="pricing-estimator", file="references/leak.md")

    assert "TOP_SECRET" not in result
    assert "is outside skill 'pricing-estimator'" in result


def test_a_missing_file_names_the_files_that_exist(
    loader: LoadSkillTool, skill_dir: Path
) -> None:
    (skill_dir / "scripts").mkdir()
    (skill_dir / "scripts" / "quote.py").write_text("print(1)\n", encoding="utf-8")

    result = loader.run(skill_name="pricing-estimator", file="references/prices.md")

    assert result == (
        "Skill 'pricing-estimator' has no file 'references/prices.md'. "
        "Its files: references/rates.md, scripts/quote.py."
    )


def test_a_directory_is_not_read_as_a_file(loader: LoadSkillTool) -> None:
    result = loader.run(skill_name="pricing-estimator", file="references")

    assert result.startswith("Skill 'pricing-estimator' has no file 'references'.")


def test_a_skill_without_reference_files_says_it_has_none(tmp_path: Path) -> None:
    skill_dir = tmp_path / "pricing-estimator"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(SKILL_MD, encoding="utf-8")

    result = _loader_for(skill_dir).run(
        skill_name="pricing-estimator", file="references/rates.md"
    )

    assert result == (
        "Skill 'pricing-estimator' has no file 'references/rates.md'. "
        "Its files: none."
    )


def test_a_binary_file_is_refused(loader: LoadSkillTool, skill_dir: Path) -> None:
    (skill_dir / "assets").mkdir()
    (skill_dir / "assets" / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe\x00")

    result = loader.run(skill_name="pricing-estimator", file="assets/logo.png")

    assert result == "File 'assets/logo.png' is not UTF-8 text, so it can't be read."


def test_a_file_over_the_size_cap_is_refused(
    loader: LoadSkillTool, skill_dir: Path
) -> None:
    big = skill_dir / "references" / "catalog.md"
    big.write_text("x" * (_MAX_FILE_BYTES + 1), encoding="utf-8")

    result = loader.run(skill_name="pricing-estimator", file="references/catalog.md")

    assert result == (
        f"File 'references/catalog.md' is {_MAX_FILE_BYTES + 1} bytes, "
        f"over the {_MAX_FILE_BYTES} byte limit for one file."
    )


def test_a_file_exactly_at_the_size_cap_is_read(
    loader: LoadSkillTool, skill_dir: Path
) -> None:
    content = "x" * _MAX_FILE_BYTES
    (skill_dir / "references" / "catalog.md").write_text(content, encoding="utf-8")

    result = loader.run(skill_name="pricing-estimator", file="references/catalog.md")

    assert result == content


def test_both_calls_report_the_skill_as_used_with_its_files_disclosed(
    loader: LoadSkillTool, skill_dir: Path
) -> None:
    used: list[SkillUsedEvent] = []
    with crewai_event_bus.scoped_handlers():

        @crewai_event_bus.on(SkillUsedEvent)
        def _record(_source: Any, event: SkillUsedEvent) -> None:
            used.append(event)

        loader.run(skill_name="pricing-estimator")
        loader.run(skill_name="pricing-estimator", file="references/rates.md")
        assert crewai_event_bus.flush(timeout=10)

    assert [event.skill_name for event in used] == [
        "pricing-estimator",
        "pricing-estimator",
    ]
    assert [event.disclosure_level for event in used] == [RESOURCES, RESOURCES]
    assert all(event.skill_path == skill_dir for event in used)


def _registry_archive() -> bytes:
    archive = BytesIO()
    with ZipFile(archive, "w") as zip_file:
        zip_file.writestr("SKILL.md", SKILL_MD)
        zip_file.writestr("references/rates.md", RATES)
    return archive.getvalue()


def test_a_skill_downloaded_from_the_repository_reads_files_from_its_cache_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Registry skills live in the pod's cache, outside the project folder."""
    from crewai.utilities import agent_utils

    project = tmp_path / "project"
    project.mkdir()
    cache_root = tmp_path / "home" / ".crewai" / "skills"
    response = MagicMock()
    response.json.return_value = {
        "version": "1.2.0",
        "file": base64.b64encode(_registry_archive()).decode(),
    }
    api = MagicMock()
    api.get_skill.return_value = response
    monkeypatch.setattr(agent_utils, "_create_plus_client_hook", lambda: api)
    monkeypatch.chdir(project)

    with patch(
        "crewai.skills.registry.SkillCacheManager",
        return_value=SkillCacheManager(cache_root=cache_root),
    ):
        skill = resolve_registry_ref(
            "@konecta/pricing-estimator@1.2.0", activate=False
        )

    assert skill.path == cache_root / "konecta" / "pricing-estimator"
    assert not skill.path.is_relative_to(project)
    loader = create_skill_loader_tool([skill])
    assert loader is not None

    assert "- **references/**: rates.md" in loader.run(skill_name="pricing-estimator")
    assert (
        loader.run(skill_name="pricing-estimator", file="references/rates.md") == RATES
    )
    assert "is outside skill" in loader.run(
        skill_name="pricing-estimator", file="../../../../project/x.md"
    )


class _RateCardLLM(BaseLLM):
    """Scripted model: load the skill, read its rate card, answer from it."""

    def call(self, messages: Any, **kwargs: Any) -> str:
        rendered = str(messages)
        if "42.50 EUR" in rendered:
            return "Thought: I have the rate.\nFinal Answer: gold costs 42.50 EUR"
        if "PRICING_INSTRUCTIONS" in rendered:
            return (
                "Thought: The skill says to read the rate card.\n"
                "Action: load_skill\n"
                'Action Input: {"skill_name": "pricing-estimator", '
                '"file": "references/rates.md"}'
            )
        return (
            "Thought: The pricing skill applies.\n"
            "Action: load_skill\n"
            'Action Input: {"skill_name": "pricing-estimator"}'
        )

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 8_192


def test_an_agent_answers_from_a_reference_file_it_read_through_the_loader(
    skill_dir: Path,
) -> None:
    agent = Agent(
        role="Pricing assistant",
        goal="Quote prices.",
        backstory="Quotes only from the rate card.",
        skills=[skill_dir.parent],
        llm=_RateCardLLM(model="rate-card-test"),
        max_iter=4,
    )

    output = agent.kickoff("How much is the gold plan?")

    assert output.raw == "gold costs 42.50 EUR"

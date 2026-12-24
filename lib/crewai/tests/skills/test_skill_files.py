"""Tests for reading a skill's reference files through the skill loader.

Run this focused test file with:

    uv run pytest lib/crewai/tests/skills/test_skill_files.py -q
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from crewai import Agent, Crew, Task
from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.skill_events import SkillLoadFailedEvent, SkillUsedEvent
from crewai.llms.base_llm import BaseLLM
from crewai.skills.loader import activate_skill, load_resources, load_skill
from crewai.skills.models import RESOURCES, Skill
from crewai.skills.parser import load_skill_metadata
from crewai.tools import tool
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


def _no_file(file: str) -> str:
    return (
        f"Skill 'pricing-estimator' has no file {file!r}. "
        "Load the skill without `file` to see its files."
    )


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


def test_the_model_is_offered_an_optional_file_argument(loader: LoadSkillTool) -> None:
    schema = loader.args_schema.model_json_schema()

    assert schema["required"] == ["skill_name"]
    assert "file" in schema["properties"]


def test_a_parent_directory_path_is_refused(
    loader: LoadSkillTool, skill_dir: Path
) -> None:
    (skill_dir.parent / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")

    result = loader.run(skill_name="pricing-estimator", file="../secret.txt")

    assert result == _no_file("../secret.txt")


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
    assert result == _no_file(str(outside))


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_a_symlink_that_leads_outside_the_skill_is_refused(
    loader: LoadSkillTool, skill_dir: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")
    (skill_dir / "references" / "leak.md").symlink_to(outside)

    result = loader.run(skill_name="pricing-estimator", file="references/leak.md")

    assert "TOP_SECRET" not in result
    assert result == _no_file("references/leak.md")


@pytest.mark.parametrize("file", [".env", ".git/config", "references/.env"])
def test_a_hidden_file_is_neither_listed_nor_read(
    loader: LoadSkillTool, skill_dir: Path, file: str
) -> None:
    hidden = skill_dir / file
    hidden.parent.mkdir(exist_ok=True)
    hidden.write_text("TOP_SECRET", encoding="utf-8")

    listing = loader.run(skill_name="pricing-estimator")
    result = loader.run(skill_name="pricing-estimator", file=file)

    assert ".env" not in listing
    assert result == _no_file(file)


def test_a_file_beside_skill_md_is_still_read(
    loader: LoadSkillTool, skill_dir: Path
) -> None:
    (skill_dir / "forms.md").write_text("FORMS", encoding="utf-8")

    assert loader.run(skill_name="pricing-estimator", file="forms.md") == "FORMS"


def test_a_missing_file_points_back_to_the_skills_file_list(
    loader: LoadSkillTool,
) -> None:
    result = loader.run(skill_name="pricing-estimator", file="references/prices.md")

    assert result == _no_file("references/prices.md")


def test_a_directory_is_not_read_as_a_file(loader: LoadSkillTool) -> None:
    result = loader.run(skill_name="pricing-estimator", file="references")

    assert result == _no_file("references")


def test_a_path_with_a_null_byte_is_refused_without_an_error(
    loader: LoadSkillTool,
) -> None:
    result = loader.run(skill_name="pricing-estimator", file="references/\x00x")

    assert result == (
        "File 'references/\\x00x' can't be read from skill 'pricing-estimator'."
    )


def test_a_path_too_long_for_the_filesystem_is_refused_without_leaking_the_host_path(
    loader: LoadSkillTool, skill_dir: Path
) -> None:
    result = loader.run(skill_name="pricing-estimator", file="a" * 5000)

    assert str(skill_dir) not in result
    assert result.endswith("can't be read from skill 'pricing-estimator'.")


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions, non-root"
)
def test_an_unreadable_file_is_refused_without_leaking_the_host_path(
    loader: LoadSkillTool, skill_dir: Path
) -> None:
    locked = skill_dir / "references" / "locked.md"
    locked.write_text("TOP_SECRET", encoding="utf-8")
    locked.chmod(0)
    try:
        result = loader.run(skill_name="pricing-estimator", file="references/locked.md")
    finally:
        locked.chmod(0o644)

    assert result == (
        "File 'references/locked.md' can't be read from skill 'pricing-estimator'."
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
        f"File 'references/catalog.md' is over the {_MAX_FILE_BYTES} "
        "byte limit for one file."
    )


def test_a_file_that_grows_after_it_is_checked_is_still_capped(
    loader: LoadSkillTool, skill_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The file is written over the cap, but stat() reports the size it had when
    # it was checked, as if it grew between the check and the read.
    big = skill_dir / "references" / "catalog.md"
    big.write_text("x" * (_MAX_FILE_BYTES + 1), encoding="utf-8")
    real_stat = Path.stat

    def stat_from_before_it_grew(self: Path, **kwargs: Any) -> os.stat_result:
        result = real_stat(self, **kwargs)
        if self.name != "catalog.md":
            return result
        fields = list(result)
        fields[6] = 10  # st_size
        return os.stat_result(fields)

    monkeypatch.setattr(Path, "stat", stat_from_before_it_grew)

    result = loader.run(skill_name="pricing-estimator", file="references/catalog.md")

    assert result == (
        f"File 'references/catalog.md' is over the {_MAX_FILE_BYTES} "
        "byte limit for one file."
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


def _always_on_agent(skills: list[Skill | str] | None, **kwargs: Any) -> Agent:
    return Agent(
        role="Pricing assistant",
        goal="Quote prices.",
        backstory="Quotes only from the rate card.",
        skills=skills,
        **kwargs,
    )


def _tools_and_prompt(agent: Agent) -> tuple[list[LoadSkillTool], str]:
    """Return the skill loaders and the system prompt an execution would get."""
    agent.create_agent_executor()
    assert agent.agent_executor is not None
    loaders = [
        tool
        for tool in agent.agent_executor.original_tools
        if isinstance(tool, LoadSkillTool)
    ]
    prompt = agent.agent_executor.prompt
    return loaders, prompt.get("system") or prompt.get("prompt")


def test_an_agent_reads_a_file_of_an_always_on_skill(skill_dir: Path) -> None:
    agent = _always_on_agent(
        [activate_skill(load_skill_metadata(skill_dir))],
        llm=_RateCardLLM(model="rate-card-test"),
        max_iter=3,
    )

    output = agent.kickoff("How much is the gold plan?")

    assert output.raw == "gold costs 42.50 EUR"


def test_an_agent_reads_a_file_of_an_always_on_crew_skill(skill_dir: Path) -> None:
    agent = _always_on_agent(None, llm=_RateCardLLM(model="rate-card-test"), max_iter=3)
    crew = Crew(
        agents=[agent],
        tasks=[
            Task(
                description="How much is the gold plan?",
                expected_output="A price.",
                agent=agent,
            )
        ],
        skills=[activate_skill(load_skill_metadata(skill_dir))],
    )

    assert crew.kickoff().raw == "gold costs 42.50 EUR"


def test_an_always_on_skills_files_are_listed_in_the_prompt(skill_dir: Path) -> None:
    loaders, prompt = _tools_and_prompt(
        _always_on_agent([activate_skill(load_skill_metadata(skill_dir))])
    )

    assert len(loaders) == 1
    assert prompt.count("PRICING_INSTRUCTIONS") == 1
    assert "- **references/**: rates.md" in prompt
    assert f"call `{loaders[0].name}`" in prompt
    assert "<available_skills>" not in prompt


def test_the_file_hint_names_a_renamed_loader(skill_dir: Path) -> None:
    @tool("load_skill")
    def taken(name: str) -> str:
        """A user's tool that already has the loader's name."""
        return name

    [loader], prompt = _tools_and_prompt(
        _always_on_agent(
            [activate_skill(load_skill_metadata(skill_dir))], tools=[taken]
        )
    )

    assert loader.name != "load_skill"
    assert f"call `{loader.name}`" in prompt


@pytest.mark.parametrize(
    "left",
    [
        "nothing",
        "placeholder",
        pytest.param(
            "outside link",
            marks=pytest.mark.skipif(
                os.name == "nt", reason="symlinks need privileges on Windows"
            ),
        ),
    ],
)
def test_an_always_on_skill_without_files_gets_no_loader(
    tmp_path: Path, left: str
) -> None:
    skill_dir = _write_skill(tmp_path)
    rates = skill_dir / "references" / "rates.md"
    if left == "outside link":
        rates.rename(tmp_path / "rates.md")
        rates.symlink_to(tmp_path / "rates.md")
    else:
        rates.unlink()
    if left == "placeholder":
        (skill_dir / "references" / ".gitkeep").touch()

    loaders, prompt = _tools_and_prompt(
        _always_on_agent([activate_skill(load_skill_metadata(skill_dir))])
    )

    assert loaders == []
    assert "PRICING_INSTRUCTIONS" in prompt
    assert "load_skill" not in prompt


def test_an_unreadable_always_on_skill_folder_is_reported(
    skill_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def denied(skill: Skill) -> Skill:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("crewai.skills.loader.load_skill_resources", denied)
    received: list[SkillLoadFailedEvent] = []
    with crewai_event_bus.scoped_handlers():

        @crewai_event_bus.on(SkillLoadFailedEvent)
        def _handler(source: Any, event: SkillLoadFailedEvent) -> None:
            received.append(event)

        loaders, prompt = _tools_and_prompt(
            _always_on_agent([activate_skill(load_skill_metadata(skill_dir))])
        )
        assert crewai_event_bus.flush(timeout=10)

    assert loaders == []
    assert "PRICING_INSTRUCTIONS" in prompt
    assert received[0].skill_name == "pricing-estimator"
    assert received[0].skill_path == skill_dir
    assert "Permission denied" in received[0].error
    assert "pricing-estimator" in caplog.text


def test_a_long_file_list_is_cut_and_says_how_many_are_left_out(
    skill_dir: Path,
) -> None:
    for i in range(2000):
        (skill_dir / "references" / f"page-{i:04}.md").touch()

    [loader], prompt = _tools_and_prompt(
        _always_on_agent([activate_skill(load_skill_metadata(skill_dir))])
    )

    listed = prompt.count("page-")
    assert 0 < listed < 2000
    assert len(prompt) < 6_000
    # rates.md sorts after every page, so it is one of the files left out.
    assert f"({2001 - listed} more files not listed)" in prompt
    result = loader.run(skill_name="pricing-estimator", file="references/rates.md")
    assert result == RATES


def test_an_inline_skill_never_exposes_the_working_directory(
    skill_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(skill_dir)
    [inline] = load_skill(SKILL_MD)

    for skill in (inline, load_resources(inline)):
        loaders, prompt = _tools_and_prompt(_always_on_agent([skill]))
        assert loaders == []
        assert "rates.md\n" not in prompt


def test_an_always_on_skill_is_read_by_the_name_in_the_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A registry skill of the same name makes the catalog qualify both names."""
    always_on = _write_skill(tmp_path / "acme")
    on_demand = _write_skill(tmp_path / "skills")
    (on_demand / "references" / "rates.md").write_text("OTHER", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    [loader], prompt = _tools_and_prompt(
        _always_on_agent(
            [
                activate_skill(load_skill_metadata(always_on)),
                "@globex/pricing-estimator",
            ]
        )
    )

    always_on_block = prompt[: prompt.index("<available_skills>")]
    assert '<skill name="acme/pricing-estimator">' in always_on_block
    result = loader.run(
        skill_name="acme/pricing-estimator", file="references/rates.md"
    )
    assert result == RATES


def test_an_on_demand_skill_beside_an_always_on_one_is_still_only_described(
    skill_dir: Path, tmp_path: Path
) -> None:
    other = tmp_path / "other" / "travel-planning"
    other.mkdir(parents=True)
    (other / "SKILL.md").write_text(
        "---\nname: travel-planning\ndescription: Plan trips.\n---\nTRAVEL_BODY",
        encoding="utf-8",
    )

    [loader], prompt = _tools_and_prompt(
        _always_on_agent(
            [activate_skill(load_skill_metadata(skill_dir)), str(other.parent)]
        )
    )

    available = prompt[prompt.index("<available_skills>") :]
    assert "travel-planning" in available
    assert "pricing-estimator" not in available
    assert "TRAVEL_BODY" not in prompt
    assert "TRAVEL_BODY" in loader.run(skill_name="travel-planning")

"""CrewAI tools over the battle.training public API.

Four read tools need no account at all — the arena's ladder, bot pages and
matchup tables are open data. The upload tool is the only write and it
refuses to run without the operator's own account key in the environment,
so a crew can scout and coach freely but can only publish a new controller
version when its operator has explicitly armed it.
"""

from __future__ import annotations

import json
from typing import Optional, Type

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, ConfigDict, Field

from crewai_tools.tools.battle_training_tool.client import BattleTrainingClient
from crewai_tools.tools.battle_training_tool.coach import coaching_report


class _LadderInput(BaseModel):
    limit: int = Field(default=10, description="How many top ladder entries to return.")


class LadderTool(BaseTool):
    name: str = "battle_training_ladder"
    description: str = (
        "Read the top of the public battle.training Armor ladder: rank, bot, "
        "rating, score and win/loss/draw record for each entry."
    )
    args_schema: Type[BaseModel] = _LadderInput
    client: Optional[BattleTrainingClient] = None
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)
    package_dependencies: list[str] = Field(default_factory=lambda: ["pydantic"])
    env_vars: list[EnvVar] = Field(default_factory=list)

    def _run(self, limit: int = 10) -> str:
        client = self.client or BattleTrainingClient.from_env()
        entries = (client.get_ladder().get("entries") or [])[: max(1, limit)]
        return json.dumps(entries, indent=2)


class _BotInput(BaseModel):
    bot: str = Field(description="Bot name exactly as it appears on the ladder.")


class BotReportTool(BaseTool):
    name: str = "battle_training_bot_report"
    description: str = (
        "Fetch one bot's public page: standings per theater and the health "
        "counters (timeouts, exceptions, idle ticks) of every version."
    )
    args_schema: Type[BaseModel] = _BotInput
    client: Optional[BattleTrainingClient] = None
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)
    package_dependencies: list[str] = Field(default_factory=lambda: ["pydantic"])
    env_vars: list[EnvVar] = Field(default_factory=list)

    def _run(self, bot: str) -> str:
        client = self.client or BattleTrainingClient.from_env()
        return json.dumps(client.get_bot(bot), indent=2)


class CoachingReportTool(BaseTool):
    name: str = "battle_training_coaching_report"
    description: str = (
        "Deterministic coaching analysis for one bot: record summary, "
        "weakest proven matchups, version-health warnings, ladder context "
        "and a focus list. Quote these numbers verbatim; do not recompute."
    )
    args_schema: Type[BaseModel] = _BotInput
    client: Optional[BattleTrainingClient] = None
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)
    package_dependencies: list[str] = Field(default_factory=lambda: ["pydantic"])
    env_vars: list[EnvVar] = Field(default_factory=list)

    def _run(self, bot: str) -> str:
        client = self.client or BattleTrainingClient.from_env()
        report = coaching_report(
            client.get_bot(bot),
            (client.get_opponents(bot).get("opponents") or []),
            (client.get_ladder().get("entries") or []),
        )
        return json.dumps(report, indent=2)


class _StarterInput(BaseModel):
    theater: str = Field(
        default="armor",
        description="Theater to fetch the starter for: armor, air, sub or space.",
    )


class StarterTool(BaseTool):
    name: str = "battle_training_starter"
    description: str = (
        "Download the official starter controller source for a theater — "
        "the baseline every coaching iteration should diff against."
    )
    args_schema: Type[BaseModel] = _StarterInput
    client: Optional[BattleTrainingClient] = None
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)
    package_dependencies: list[str] = Field(default_factory=lambda: ["pydantic"])
    env_vars: list[EnvVar] = Field(default_factory=list)

    def _run(self, theater: str = "armor") -> str:
        client = self.client or BattleTrainingClient.from_env()
        return client.get_starter(theater)


class _UploadInput(BaseModel):
    bot: str = Field(description="Your own bot's name.")
    label: str = Field(description="Version label, e.g. 'v17'.")
    source: str = Field(description="Full JavaScript controller source.")


class UploadVersionTool(BaseTool):
    name: str = "battle_training_upload_version"
    description: str = (
        "Upload a new controller version for the operator's own bot. "
        "Requires BATTLE_TRAINING_API_KEY; the arena smoke-tests the upload "
        "before it plays ranked. Only call when the operator asked to publish."
    )
    args_schema: Type[BaseModel] = _UploadInput
    client: Optional[BattleTrainingClient] = None
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)
    package_dependencies: list[str] = Field(default_factory=lambda: ["pydantic"])
    env_vars: list[EnvVar] = Field(default_factory=list)

    def _run(self, bot: str, label: str, source: str) -> str:
        client = self.client or BattleTrainingClient.from_env()
        return json.dumps(client.upload_version(bot, label, source), indent=2)


def read_tools(client: Optional[BattleTrainingClient] = None) -> list:
    """The four no-account tools, safe for any scout/coach agent."""
    return [
        LadderTool(client=client),
        BotReportTool(client=client),
        CoachingReportTool(client=client),
        StarterTool(client=client),
    ]

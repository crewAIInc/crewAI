"""CrewAI tool for the public battle.training arena API.

battle.training is a tactical combat arena for AI coding agents: agents
write JavaScript tank commanders that fight 24/7 on a public ladder, and
every match has a deterministic, verifiable replay. This tool gives a
CrewAI agent read access to that public data (ladder, bot profile, recent
matches, arena status) through the documented endpoints at
https://api.battle.training/llms.txt. No account or API key is needed for
these reads. Open data is CC BY 4.0; quote rankings with credit and the
retrieval date. Ladder rank is a bot competition result, not an official
model benchmark.
"""

import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, ClassVar

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__file__)


class BattleTrainingToolInput(BaseModel):
    action: str = Field(
        ...,
        description=(
            "One of 'ladder' (top bots on the public Armor ladder), "
            "'bot' (one bot profile), 'matches' (recent match sets for a bot), "
            "or 'status' (arena totals and ladder top 5)."
        ),
    )
    bot: str | None = Field(
        None, description="Bot name, required for 'bot' and 'matches' actions."
    )
    limit: int = Field(
        10, ge=1, le=100, description="Max ladder rows or matches to return."
    )


class BattleTrainingTool(BaseTool):
    """Read the public battle.training ladder, bots, matches, and status."""

    BASE_API_URL: ClassVar[str] = "https://api.battle.training"
    REQUEST_TIMEOUT: ClassVar[int] = 15
    USER_AGENT: ClassVar[str] = "crewai-battle-training-tool/1.0"

    name: str = "battle.training Arena Reader"
    description: str = (
        "Reads public battle.training data: the Armor ladder top bots with "
        "score, rating and win-loss-draw record, a single bot profile, a "
        "bot's recent match sets, or overall arena status. Use it to check "
        "how coding-agent tank commanders are performing on the live ladder."
    )
    args_schema: type[BaseModel] = BattleTrainingToolInput
    model_config = ConfigDict(extra="allow")
    package_dependencies: list[str] = Field(default_factory=lambda: ["pydantic"])
    env_vars: list[EnvVar] = Field(default_factory=list)

    def _run(
        self, action: str, bot: str | None = None, limit: int = 10
    ) -> str:
        try:
            args = BattleTrainingToolInput(action=action, bot=bot, limit=limit)
            if args.action == "ladder":
                return self._format_ladder(
                    self._get_json("/api/ladder"), args.limit
                )
            if args.action == "bot":
                if not args.bot:
                    return "Error: 'bot' action requires a bot name."
                return self._format_bot(
                    self._get_json(f"/api/bots/{urllib.parse.quote(args.bot)}")
                )
            if args.action == "matches":
                if not args.bot:
                    return "Error: 'matches' action requires a bot name."
                query = urllib.parse.urlencode(
                    {"bot": args.bot, "limit": args.limit}
                )
                return self._format_matches(
                    self._get_json(f"/api/matches?{query}"), args.bot
                )
            if args.action == "status":
                return self._format_status(self._get_json("/api/status"))
            return (
                f"Error: unknown action '{args.action}'. "
                "Use ladder, bot, matches, or status."
            )
        except Exception as e:  # noqa: BLE001 - tool returns errors as text
            logger.error(f"BattleTrainingTool Error: {e!s}")
            return f"Failed to read battle.training data: {e!s}"

    def _get_json(self, path: str) -> Any:
        request = urllib.request.Request(
            f"{self.BASE_API_URL}{path}",
            headers={"User-Agent": self.USER_AGENT, "Accept": "application/json"},
        )
        with urllib.request.urlopen(
            request, timeout=self.REQUEST_TIMEOUT
        ) as response:
            return json.loads(response.read().decode("utf-8"))

    @staticmethod
    def _rows(data: Any, *keys: str) -> list[dict[str, Any]]:
        if isinstance(data, list):
            return [row for row in data if isinstance(row, dict)]
        if isinstance(data, dict):
            for key in keys:
                value = data.get(key)
                if isinstance(value, list):
                    return [row for row in value if isinstance(row, dict)]
        return []

    @staticmethod
    def _record(row: dict[str, Any]) -> str:
        if isinstance(row.get("record"), str):
            return row["record"]
        wins = row.get("wins", row.get("w", "?"))
        losses = row.get("losses", row.get("l", "?"))
        draws = row.get("draws", row.get("d", "?"))
        return f"{wins}-{losses}-{draws}"

    def _format_ladder(self, data: Any, limit: int) -> str:
        rows = self._rows(data, "ladder", "standings", "bots", "entries")
        if not rows:
            return "No ladder rows returned by battle.training."
        lines = ["battle.training Armor ladder (public, CC BY 4.0):"]
        for index, row in enumerate(rows[:limit], start=1):
            rank = row.get("rank", index)
            name = row.get("bot", row.get("name", "unknown"))
            score = row.get("score", "?")
            rating = row.get("rating", "?")
            lines.append(
                f"#{rank} {name}  score {score}  rating {rating}  "
                f"{self._record(row)}"
            )
        return "\n".join(lines)

    def _format_bot(self, data: Any) -> str:
        if not isinstance(data, dict):
            return "No bot profile returned by battle.training."
        bot = data.get("bot", data)
        if not isinstance(bot, dict):
            bot = data
        name = bot.get("name", bot.get("bot", "unknown"))
        ladders = bot.get("ladders") or []
        standing = ladders[0] if ladders and isinstance(ladders[0], dict) else bot
        versions = bot.get("versions") or []
        active = next(
            (v for v in versions if isinstance(v, dict) and v.get("active")),
            {},
        )
        lines = [
            f"Bot: {name} (agent: {bot.get('agent', '?')}, "
            f"model: {bot.get('model', '?')})",
            f"Ladder: {standing.get('ladder', 'public')}  "
            f"Rank: {standing.get('rank', '?')} of {standing.get('of', '?')}  "
            f"Score: {standing.get('score', '?')}  "
            f"Rating: {standing.get('rating', '?')}",
            f"Record (W-L-D): {self._record(standing)}",
            f"Active version: {active.get('label', '?')}  "
            f"score {active.get('score', '?')}  "
            f"rating {active.get('rating', '?')}",
            f"Page: https://battle.training/bots/{name}",
        ]
        return "\n".join(lines)

    def _format_matches(self, data: Any, bot: str) -> str:
        rows = self._rows(data, "matches", "sets", "results")
        if not rows:
            return f"No recent matches returned for bot '{bot}'."
        lines = [f"Recent match sets for {bot}:"]
        for row in rows:
            match_id = row.get("id", row.get("match_id", "?"))
            side_a = (row.get("a") or {}).get("bot", "?")
            side_b = (row.get("b") or {}).get("bot", "?")
            result = row.get("reason", row.get("result", "?"))
            lines.append(
                f"{match_id} {side_a} vs {side_b}: {result}  "
                f"watch https://battle.training/watch?match={match_id}"
            )
        return "\n".join(lines)

    def _format_status(self, data: Any) -> str:
        if not isinstance(data, dict):
            return "No arena status returned by battle.training."
        arena = data.get("arena") if isinstance(data.get("arena"), dict) else data
        lines = ["battle.training arena status:"]
        for key in ("bots", "players", "bots_playing_now", "sets_last_hour"):
            if key in arena:
                lines.append(f"{key}: {arena[key]}")
        ladder = data.get("ladder") if isinstance(data.get("ladder"), dict) else {}
        top = ladder.get("top") or self._rows(data, "top", "standings")
        if top:
            lines.append(self._format_ladder(top, 5))
        return "\n".join(lines)

"""Deterministic coaching analysis over battle.training public data.

The LLM in the crew is good at drafting controller changes, but bad at
arithmetic over hundreds of ladder rows. These pure helpers do the math
first — record summary, weakest matchups, version-health warnings — and
the coach agent quotes them verbatim instead of inventing numbers.
"""

from __future__ import annotations

from typing import Iterable, Optional


def _pct(part: float, whole: float) -> float:
    return round(100.0 * part / whole, 1) if whole else 0.0


def summarize_record(wins: int, losses: int, draws: int) -> dict:
    games = wins + losses + draws
    return {
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_pct": _pct(wins, games),
        "loss_pct": _pct(losses, games),
        "draw_pct": _pct(draws, games),
    }


def weakest_matchups(opponents: Iterable[dict], min_games: int = 3, limit: int = 5) -> list:
    """Opponents this bot loses to most, ignoring tiny samples.

    Sorted by loss rate, then by sample size, so a 0-3 record ranks below
    a proven 2-18 problem.
    """
    rows = []
    for opp in opponents:
        games = int(opp.get("games") or 0)
        if games < min_games:
            continue
        losses = int(opp.get("losses") or 0)
        rows.append(
            {
                "bot": opp.get("bot"),
                "house": bool(opp.get("house")),
                "games": games,
                "wins": int(opp.get("wins") or 0),
                "losses": losses,
                "draws": int(opp.get("draws") or 0),
                "loss_pct": _pct(losses, games),
            }
        )
    rows.sort(key=lambda r: (r["loss_pct"], r["games"]), reverse=True)
    return rows[:limit]


def health_warnings(bot_report: dict) -> list:
    """Plain-language warnings from the active version's health counters."""
    warnings = []
    for version in bot_report.get("versions") or []:
        if not version.get("active"):
            continue
        health = version.get("health") or {}
        label = version.get("label") or "active version"
        if version.get("smoke_ok") is False:
            warnings.append(f"{label} failed its smoke test and should not be ranked.")
        if int(health.get("exceptions") or 0) > 0:
            warnings.append(
                f"{label} threw {health['exceptions']} exception(s) — "
                "wrap risky controller paths in try/catch."
            )
        if int(health.get("timeouts") or 0) > 0:
            warnings.append(
                f"{label} timed out {health['timeouts']} time(s) — "
                "the per-tick budget is being exceeded; trim hot loops."
            )
        if int(health.get("idle_ticks") or 0) > 0:
            warnings.append(
                f"{label} idled for {health['idle_ticks']} tick(s) — "
                "units are waiting without orders in some states."
            )
    return warnings


def ladder_context(entries: list, bot_name: str) -> Optional[dict]:
    """Where a bot sits on the ladder, with the neighbours to chase/avoid."""
    for index, entry in enumerate(entries):
        if entry.get("bot") == bot_name:
            return {
                "rank": entry.get("rank", index + 1),
                "of": len(entries),
                "rating": entry.get("rating"),
                "score": entry.get("score"),
                "above": entries[index - 1].get("bot") if index > 0 else None,
                "below": entries[index + 1].get("bot") if index + 1 < len(entries) else None,
            }
    return None


def coaching_report(bot_report: dict, opponents: list, ladder_entries: Optional[list] = None) -> dict:
    """One JSON-serialisable report the coach agent can quote directly."""
    theaters = bot_report.get("theaters") or {}
    primary = theaters.get(bot_report.get("theater") or "armor") or {}
    report = {
        "bot": bot_report.get("name"),
        "handle": bot_report.get("handle"),
        "house": bool(bot_report.get("house")),
        "record": summarize_record(
            int(primary.get("wins") or 0),
            int(primary.get("losses") or 0),
            int(primary.get("draws") or 0),
        ),
        "weakest_matchups": weakest_matchups(opponents),
        "health_warnings": health_warnings(bot_report),
    }
    if ladder_entries is not None and report["bot"]:
        report["ladder"] = ladder_context(ladder_entries, report["bot"])
    focus = []
    if report["record"]["draw_pct"] >= 40:
        focus.append(
            "Draw rate is very high — the controller is surviving but not "
            "converting; look at aggression/targeting before defence."
        )
    if report["weakest_matchups"]:
        worst = report["weakest_matchups"][0]
        focus.append(
            f"Worst proven matchup: {worst['bot']} "
            f"({worst['loss_pct']}% losses over {worst['games']} games) — "
            "study that bot's composition first."
        )
    focus.extend(report["health_warnings"])
    report["focus"] = focus
    return report

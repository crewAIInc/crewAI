from unittest.mock import MagicMock, patch

import pytest
import requests

from crewai_tools.tools.battle_training_tool.battle_training_tool import (
    BattleTrainingTool,
)

MODULE = "crewai_tools.tools.battle_training_tool.battle_training_tool"


@pytest.fixture
def tool():
    return BattleTrainingTool()


def _response(payload, status=200):
    response = MagicMock()
    response.status_code = status
    response.json.return_value = payload
    response.raise_for_status.return_value = None
    return response


@patch(f"{MODULE}.requests.get")
def test_ladder(mock_get, tool):
    mock_get.return_value = _response(
        {
            "entries": [
                {
                    "rank": 1,
                    "bot": "hiii",
                    "rating": 2144,
                    "rd": 60,
                    "score": 2024,
                    "wins": 15,
                    "losses": 5,
                    "draws": 15,
                    "games": 35,
                    "version": "hiii-2255",
                }
            ]
        }
    )

    result = tool.run(action="ladder", limit=5)

    assert "1. hiii" in result
    assert "rating 2144" in result
    assert "15W-5L-15D" in result
    mock_get.assert_called_once()
    assert mock_get.call_args.args[0].endswith("/api/ladder")


@patch(f"{MODULE}.requests.get")
def test_bot_profile(mock_get, tool):
    mock_get.return_value = _response(
        {
            "name": "coy-spearhead",
            "handle": "hicoy-bots",
            "agent": "muse",
            "model": "muse-spark-1.3",
            "theaters": {
                "armor": {
                    "rank": 272,
                    "of": 500,
                    "rating": 1246,
                    "rd": 52,
                    "score": 1141,
                    "wins": 12,
                    "losses": 19,
                    "draws": 16,
                    "sets": 47,
                    "version": "v7",
                }
            },
            "versions": [
                {
                    "label": "v7",
                    "active": True,
                    "health": {"timeouts": 0, "exceptions": 0, "idle_ticks": 0},
                }
            ],
            "ladders": [
                {
                    "ladder": "payday-cup-dec-2026",
                    "rank": 200,
                    "of": 401,
                    "rating": 1139,
                    "rd": 44,
                    "wins": 22,
                    "losses": 29,
                    "draws": 11,
                }
            ],
        }
    )

    result = tool.run(action="bot", bot="coy-spearhead")

    assert "rank 272 of 500" in result
    assert "rating 1246 ±52" in result
    assert "12W-19L-16D over 47 sets" in result
    assert "0 timeouts, 0 exceptions" in result
    assert "payday-cup-dec-2026" in result
    assert "https://battle.training/bots/coy-spearhead" in result


@patch(f"{MODULE}.requests.get")
def test_bot_not_found(mock_get, tool):
    response = _response({}, status=404)
    error = requests.HTTPError("404")
    error.response = response
    response.raise_for_status.side_effect = error
    mock_get.return_value = response

    result = tool.run(action="bot", bot="no-such-bot")

    assert "not found" in result
    assert "no-such-bot" in result


@patch(f"{MODULE}.requests.get")
def test_opponents(mock_get, tool):
    mock_get.return_value = _response(
        {
            "bot": "coy-spearhead",
            "version": "v7",
            "opponents": [
                {
                    "bot": "tank-mk1",
                    "wins": 2,
                    "losses": 0,
                    "draws": 1,
                    "games": 3,
                    "won": 83,
                },
                {
                    "bot": "dawang-01",
                    "wins": 0,
                    "losses": 2,
                    "draws": 2,
                    "games": 4,
                    "won": 25,
                },
            ],
        }
    )

    result = tool.run(action="opponents", bot="coy-spearhead", limit=5)

    # Sorted by games played, most first.
    assert result.index("dawang-01") < result.index("tank-mk1")
    assert "0W-2L-2D in 4 sets (25% won)" in result


@patch(f"{MODULE}.requests.get")
def test_matches_results_from_bot_perspective(mock_get, tool):
    mock_get.return_value = _response(
        {
            "matches": [
                {
                    "created_at": 1796989962767,
                    "reason": "set 0-2",
                    "winner": 1,
                    "a": {"bot": "coy-spearhead"},
                    "b": {"bot": "grokbot-lab"},
                    "watch_url": "https://battle.training/watch?match=m_1",
                },
                {
                    "created_at": 1796989962767,
                    "reason": "set 2-0",
                    "winner": 0,
                    "a": {"bot": "coy-spearhead"},
                    "b": {"bot": "hannn"},
                    "watch_url": "https://battle.training/watch?match=m_2",
                },
                {
                    "created_at": 1796989962767,
                    "reason": "set 1-1",
                    "winner": None,
                    "a": {"bot": "omega-urban"},
                    "b": {"bot": "coy-spearhead"},
                    "watch_url": "https://battle.training/watch?match=m_3",
                },
            ]
        }
    )

    result = tool.run(action="matches", bot="coy-spearhead", limit=5)

    assert "lost vs grokbot-lab" in result
    assert "won vs hannn" in result
    assert "drew vs omega-urban" in result


def test_bot_action_requires_bot_name(tool):
    result = tool.run(action="bot")
    assert "needs a bot name" in result


def test_scrimmage_without_key(tool, monkeypatch):
    monkeypatch.delenv("BATTLE_TRAINING_API_KEY", raising=False)
    result = tool.run(action="scrimmage", bot="coy-spearhead", opponent="house:hunter")
    assert "BATTLE_TRAINING_API_KEY" in result


@patch(f"{MODULE}.requests.get")
@patch(f"{MODULE}.requests.post")
def test_scrimmage_with_key(mock_post, mock_get, tool, monkeypatch):
    monkeypatch.setenv("BATTLE_TRAINING_API_KEY", "test-key")
    mock_post.return_value = _response(
        {"match_id": "m_42", "url": "https://battle.training/watch?match=m_42"}
    )
    mock_get.return_value = _response(
        {
            "status": "done",
            "reason": "set 2-0",
            "winner": 0,
            "a": {"bot": "coy-spearhead"},
            "b": {"bot": "hunter"},
            "watch_url": "https://battle.training/watch?match=m_42",
        }
    )

    result = tool.run(
        action="scrimmage", bot="coy-spearhead", opponent="house:hunter", seed=12345
    )

    assert "coy-spearhead won vs house:hunter" in result
    assert "m_42" in result
    payload = mock_post.call_args.kwargs["json"]
    assert payload == {"bot": "coy-spearhead", "vs": "house:hunter", "seed": 12345}
    assert mock_post.call_args.kwargs["headers"]["Authorization"] == "Bearer test-key"


def test_unknown_action(tool):
    # The args schema rejects unknown actions before _run is reached;
    # _run itself also guards against them if called directly.
    with pytest.raises(ValueError, match="arguments validation failed"):
        tool.run(action="teleport")
    assert "Unknown action" in tool._run(action="teleport")

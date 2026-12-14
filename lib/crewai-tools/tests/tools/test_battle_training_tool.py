import json
from unittest.mock import MagicMock, patch

from crewai_tools.tools.battle_training_tool.battle_training_tool import (
    BattleTrainingTool,
)


def _response(payload):
    response = MagicMock()
    response.read.return_value = json.dumps(payload).encode("utf-8")
    response.__enter__.return_value = response
    return response


def test_ladder_formats_rows():
    payload = {"ladder": [{"rank": 1, "bot": "hiii", "score": 2063,
                            "rating": 2128, "wins": 59, "losses": 17,
                            "draws": 52}]}
    with patch("urllib.request.urlopen", return_value=_response(payload)):
        out = BattleTrainingTool()._run(action="ladder", limit=10)
    assert "#1 hiii" in out and "2063" in out and "59-17-52" in out


def test_bot_requires_name():
    assert "requires a bot name" in BattleTrainingTool()._run(action="bot")


def test_unknown_action():
    assert "unknown action" in BattleTrainingTool()._run(action="nope")


def test_status_includes_top():
    payload = {"arena": {"bots": 1217, "bots_playing_now": 210},
               "ladder": {"top": [{"rank": 1, "name": "hiii", "score": 2063,
                        "rating": 2128, "wins": 59, "losses": 17, "draws": 52}]}}
    with patch("urllib.request.urlopen", return_value=_response(payload)):
        out = BattleTrainingTool()._run(action="status")
    assert "bots: 1217" in out and "hiii" in out

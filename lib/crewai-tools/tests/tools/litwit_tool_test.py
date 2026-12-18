import json
from unittest.mock import MagicMock, patch

from crewai_tools.tools.litwit_tool.litwit_tool import (
    LitWitAttestTool,
    LitWitVerifyTool,
)

HASH = "1f139f88aa65db08ea24cd67673ee611c3d8b7b9ea6e5e9c8ae73e8313983dca"


def test_verify_tool():
    mock_litwit = MagicMock()
    mock_litwit.verify.return_value = {"matches": [{"entry_id": "lw-000030"}]}
    with patch.dict("sys.modules", {"litwit": mock_litwit}):
        result = LitWitVerifyTool()._run(HASH)
    assert json.loads(result)["matches"][0]["entry_id"] == "lw-000030"
    mock_litwit.verify.assert_called_once_with(HASH)


def test_attest_tool_requires_key(monkeypatch):
    monkeypatch.delenv("LITWIT_PRIVATE_KEY", raising=False)
    result = LitWitAttestTool()._run("text", "Title")
    assert "LITWIT_PRIVATE_KEY" in result

from unittest.mock import patch

import httpx
import pytest

from crewai_tools import ProofTaskDeliveryTool
from crewai_tools.tools.prooftask_tool.prooftask_tool import TEMPLATES


def test_evidence_stays_local() -> None:
    slug, version, digest = TEMPLATES["chatbot"]
    tool = ProofTaskDeliveryTool()
    with patch("httpx.get") as get:
        get.return_value.json.return_value = {
            "slug": slug,
            "version": version,
            "digest": digest,
            "template": {
                "version": version,
                "digest": digest,
                "criteria": [
                    {"id": "handoff", "evidenceRequired": "Tickets"},
                    {"id": "voice", "evidenceRequired": "Audio", "optional": True},
                ],
            },
        }
        assert tool.run(scenario="chatbot")["missing"] == ["handoff"]
        refs = {"handoff": "local-report"}
        result = tool.run(scenario="chatbot", evidence=refs)
        assert result["status"] == "READY_FOR_REVIEW"
        assert "local-report" not in repr((get.call_args_list, result))
        assert get.call_args.kwargs["follow_redirects"] is False
        assert tool.run(scenario="chatbot", evidence=refs, optional=["voice"])[
            "missing"
        ] == ["voice"]
        assert (
            tool.run(scenario="chatbot", evidence={"handoff": " "})["status"] == "HOLD"
        )
        with pytest.raises(ValueError, match="Unknown criterion"):
            tool.run(scenario="chatbot", evidence={"typo": "report"})
        get.return_value.json.return_value["version"] = version + 1
        with pytest.raises(ValueError, match="Pause review"):
            tool.run(scenario="chatbot", evidence=refs)


def test_timeout_blocks_review() -> None:
    with (
        patch("httpx.get", side_effect=httpx.ReadTimeout("timeout")),
        pytest.raises(ValueError, match="Pause review"),
    ):
        ProofTaskDeliveryTool().run(scenario="website")

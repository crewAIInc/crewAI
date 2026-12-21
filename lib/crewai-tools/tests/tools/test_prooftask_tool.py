from unittest.mock import patch

from crewai_tools import ProofTaskDeliveryTool
from crewai_tools.tools.prooftask_tool.prooftask_tool import TEMPLATES
import httpx
import pytest


def test_evidence_stays_local(monkeypatch: pytest.MonkeyPatch) -> None:
    # Fixed vector from ProofTask hashArtifact("result-template-content/v1", ...).
    slug, version = "customer-support-agent", 4
    digest = "1735b40ff9c8175b6df4e499202064563639c3722d52297a63783b01c0a3f96a"
    monkeypatch.setitem(TEMPLATES, "chatbot", (slug, version, digest))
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
                    {"id": "handoff", "evidenceRequired": "Tickets ✓"},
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
        # Keep both digest fields intact while changing a required instruction.
        response = get.return_value.json.return_value
        handoff = response["template"]["criteria"][0]
        handoff["evidenceRequired"] = "Different evidence"
        with pytest.raises(ValueError, match="Pause review"):
            tool.run(scenario="chatbot", evidence=refs)
        handoff["evidenceRequired"] = "Tickets ✓"
        response["version"] = version + 1
        with pytest.raises(ValueError, match="Pause review"):
            tool.run(scenario="chatbot", evidence=refs)


def test_timeout_blocks_review() -> None:
    with (
        patch("httpx.get", side_effect=httpx.ReadTimeout("timeout")),
        pytest.raises(ValueError, match="Pause review"),
    ):
        ProofTaskDeliveryTool().run(scenario="website")

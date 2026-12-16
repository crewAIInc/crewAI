"""Regression tests for StepExecutor VISION_IMAGE sentinel validation."""

from __future__ import annotations

import base64

import pytest

from crewai.agents.step_executor import (
    ALLOWED_VISION_IMAGE_MEDIA_TYPES,
    StepExecutor,
)


VALID_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake-image-bytes").decode("ascii")


class TestVisionSentinelValidation:
    """Validate strict MIME allowlist and base64 checking for VISION_IMAGE sentinels."""

    @pytest.mark.parametrize("media_type", sorted(ALLOWED_VISION_IMAGE_MEDIA_TYPES))
    def test_accepts_allowed_media_types_with_valid_base64(
        self, media_type: str
    ) -> None:
        raw = f"VISION_IMAGE:{media_type}:{VALID_B64}"
        parsed = StepExecutor._parse_vision_sentinel(raw)
        assert parsed == (media_type, VALID_B64)

        obs = StepExecutor._build_observation_message(raw)
        assert obs["role"] == "user"
        assert isinstance(obs["content"], list)
        assert obs["content"][1] == {
            "type": "image_url",
            "image_url": {"url": f"data:{media_type};base64,{VALID_B64}"},
        }

    def test_normalizes_uppercase_and_surrounding_whitespace(self) -> None:
        raw = f"VISION_IMAGE: IMAGE/PNG : {VALID_B64}\n"
        parsed = StepExecutor._parse_vision_sentinel(raw)
        assert parsed == ("image/png", VALID_B64)

    @pytest.mark.parametrize(
        "malicious_media_type",
        [
            "text/html",
            "image/svg+xml",
            "application/javascript",
            "image/png;charset=utf-8",
            "image/png;base64,extra",
            "",
            "   ",
            "image/png\r\nX-Injected: 1",
        ],
    )
    def test_rejects_disallowed_or_parameterized_media_types(
        self, malicious_media_type: str
    ) -> None:
        raw = f"VISION_IMAGE:{malicious_media_type}:{VALID_B64}"
        assert StepExecutor._parse_vision_sentinel(raw) is None

        obs = StepExecutor._build_observation_message(raw)
        assert obs == {"role": "user", "content": f"Observation: {raw}"}

    @pytest.mark.parametrize(
        "invalid_payload",
        [
            "",
            "   ",
            "not-valid-base64!!!",
            "abc",
            "====",
            f"{VALID_B64}\n{VALID_B64}",
            "abc def==",
            "non-ascii-\u2603",
        ],
    )
    def test_rejects_empty_or_invalid_base64_payloads(
        self, invalid_payload: str
    ) -> None:
        raw = f"VISION_IMAGE:image/png:{invalid_payload}"
        assert StepExecutor._parse_vision_sentinel(raw) is None

        obs = StepExecutor._build_observation_message(raw)
        assert obs == {"role": "user", "content": f"Observation: {raw}"}

    def test_plain_tool_output_remains_plain_observation(self) -> None:
        raw = "Just a normal tool result"
        assert StepExecutor._parse_vision_sentinel(raw) is None
        assert StepExecutor._build_observation_message(raw) == {
            "role": "user",
            "content": "Observation: Just a normal tool result",
        }

    def test_native_tool_calls_rejects_malicious_sentinel_and_accepts_valid(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from crewai.utilities.planning_types import TodoItem

        todo = TodoItem(step_number=1, description="inspect output")
        executor = StepExecutor(
            llm=MagicMock(), tools=[], agent=SimpleNamespace(verbose=False)
        )

        malicious_raw = f"VISION_IMAGE:text/html:{VALID_B64}"
        fake_call_result = SimpleNamespace(
            func_name="fetch_page",
            result=malicious_raw,
            result_as_answer=False,
            tool_message={
                "role": "tool",
                "tool_call_id": "call_1",
                "content": malicious_raw,
            },
        )
        monkeypatch.setattr(
            "crewai.agents.step_executor.build_tool_calls_assistant_message",
            lambda _tc: ({"role": "assistant", "content": ""}, []),
        )
        monkeypatch.setattr(
            "crewai.agents.step_executor.execute_single_native_tool_call",
            lambda *a, **kw: fake_call_result,
        )
        monkeypatch.setattr(
            "crewai.agents.step_executor.extract_tool_call_info",
            lambda _tc: ("call_1", "fetch_page", {}),
        )
        monkeypatch.setattr(
            "crewai.agents.step_executor.check_repeated_tool_call",
            lambda *a, **kw: "",
        )

        messages: list = []
        result = executor._execute_native_tool_calls(
            [object()], messages, todo, [], {}
        )
        assert result == malicious_raw
        assert messages[-1]["content"] == malicious_raw

        valid_raw = f"VISION_IMAGE:image/webp:{VALID_B64}"
        fake_call_result.result = valid_raw
        fake_call_result.tool_message = {
            "role": "tool",
            "tool_call_id": "call_2",
            "content": valid_raw,
        }
        messages_valid: list = []
        result_valid = executor._execute_native_tool_calls(
            [object()], messages_valid, todo, [], {}
        )
        assert result_valid == "[image]"
        assert messages_valid[-1]["content"] == [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/webp;base64,{VALID_B64}"},
            }
        ]

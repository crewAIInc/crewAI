import json
from unittest.mock import MagicMock, patch

import pytest

from crewai_tools.tools.dalle_tool.dalle_tool import DallETool


@patch("crewai_tools.tools.dalle_tool.dalle_tool.OpenAI")
def test_gpt_image_1_uses_defaults_and_returns_base64_data_url(
    mock_openai: MagicMock,
) -> None:
    client = mock_openai.return_value
    client.images.generate.return_value = MagicMock(
        data=[MagicMock(url=None, revised_prompt=None, b64_json="Zm9v")]
    )

    result = json.loads(DallETool()._run(image_description="a red fox"))

    request = client.images.generate.call_args.kwargs
    assert request["model"] == "gpt-image-1"
    assert request["quality"] == "auto"
    assert result == {"image_url": "data:image/png;base64,Zm9v"}


@patch("crewai_tools.tools.dalle_tool.dalle_tool.OpenAI")
def test_dall_e_3_still_returns_url_and_revised_prompt(mock_openai: MagicMock) -> None:
    client = mock_openai.return_value
    client.images.generate.return_value = MagicMock(
        data=[
            MagicMock(
                url="https://example.com/fox.png",
                revised_prompt="A red fox",
                b64_json=None,
            )
        ]
    )

    result = json.loads(
        DallETool(model="dall-e-3", quality="standard")._run(
            image_description="a red fox"
        )
    )

    assert result == {
        "image_url": "https://example.com/fox.png",
        "image_description": "A red fox",
    }


def test_gpt_image_1_rejects_unsupported_size() -> None:
    with pytest.raises(ValueError, match="does not support size"):
        DallETool(size="256x256")._run(image_description="a red fox")

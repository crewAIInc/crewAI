import json
from unittest.mock import MagicMock, patch

import pytest

from crewai_tools.tools.dalle_tool.dalle_tool import DallETool


@patch("crewai_tools.tools.dalle_tool.dalle_tool.OpenAI")
def test_default_model_uses_supported_model_and_returns_base64_data_url(
    mock_openai: MagicMock,
) -> None:
    client = mock_openai.return_value
    client.images.generate.return_value = MagicMock(
        data=[MagicMock(url=None, revised_prompt=None, b64_json="Zm9v")]
    )

    result = json.loads(DallETool()._run(image_description="a red fox"))

    request = client.images.generate.call_args.kwargs
    assert request["model"] == "gpt-image-2.6-sunburst"
    # The quality default is model-aware: "auto" for the gpt-image models.
    assert request["quality"] == "auto"
    assert request["size"] == "1024x1024"
    assert result == {"image_url": "data:image/png;base64,Zm9v"}


@patch("crewai_tools.tools.dalle_tool.dalle_tool.OpenAI")
def test_dall_e_3_defaults_quality_to_standard_and_returns_url(
    mock_openai: MagicMock,
) -> None:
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
        DallETool(model="dall-e-3")._run(image_description="a red fox")
    )

    request = client.images.generate.call_args.kwargs
    # A legacy DALL-E model must not receive the gpt-image "auto" default.
    assert request["quality"] == "standard"
    assert result == {
        "image_url": "https://example.com/fox.png",
        "image_description": "A red fox",
    }


@patch("crewai_tools.tools.dalle_tool.dalle_tool.OpenAI")
def test_dall_e_3_accepts_legacy_hd_quality(mock_openai: MagicMock) -> None:
    client = mock_openai.return_value
    client.images.generate.return_value = MagicMock(
        data=[MagicMock(url="https://example.com/fox.png", revised_prompt=None, b64_json=None)]
    )

    DallETool(model="dall-e-3", quality="hd")._run(image_description="a red fox")

    assert client.images.generate.call_args.kwargs["quality"] == "hd"


@patch("crewai_tools.tools.dalle_tool.dalle_tool.OpenAI")
def test_dall_e_2_defaults_quality_to_standard(mock_openai: MagicMock) -> None:
    client = mock_openai.return_value
    client.images.generate.return_value = MagicMock(
        data=[MagicMock(url="https://example.com/fox.png", revised_prompt=None, b64_json=None)]
    )

    DallETool(model="dall-e-2", size="512x512")._run(image_description="a red fox")

    assert client.images.generate.call_args.kwargs["quality"] == "standard"


@pytest.mark.parametrize("quality", ["standard", "hd"])
def test_gpt_image_model_rejects_dall_e_only_quality(quality: str) -> None:
    with pytest.raises(ValueError, match="does not support quality"):
        DallETool(quality=quality)._run(image_description="a red fox")


def test_dall_e_model_rejects_gpt_image_only_quality() -> None:
    with pytest.raises(ValueError, match="does not support quality"):
        DallETool(model="dall-e-3", quality="auto")._run(image_description="a red fox")


def test_gpt_image_model_rejects_unsupported_size() -> None:
    with pytest.raises(ValueError, match="does not support size"):
        DallETool(size="256x256")._run(image_description="a red fox")

from unittest.mock import MagicMock, patch

from crewai_tools.tools.dalle_tool.dalle_tool import DallETool


@patch("crewai_tools.tools.dalle_tool.dalle_tool.OpenAI")
def test_default_model_and_quality_are_supported_by_openai_images_api(
    mock_openai: MagicMock,
) -> None:
    client = mock_openai.return_value
    client.images.generate.return_value = MagicMock(
        data=[MagicMock(url="https://example.com/fox.png", revised_prompt="A red fox")]
    )

    result = DallETool()._run(image_description="a red fox")

    request = client.images.generate.call_args.kwargs
    assert request["model"] == "gpt-image-1"
    assert request["quality"] == "auto"
    assert '"image_url": "https://example.com/fox.png"' in result

"""Tests for DallETool input validation."""

from unittest.mock import MagicMock, patch

import pytest

from crewai_tools.tools.dalle_tool.dalle_tool import DallETool


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"image_description": None},
        {"image_description": ""},
        {"image_description": "   "},
        {"image_description": 123},
    ],
)
def test_blank_image_description_is_rejected_without_a_client(kwargs) -> None:
    """A missing or blank description must not reach the OpenAI client.

    Constructing ``OpenAI()`` first meant a missing description raised a
    credentials error when no API key was configured, and a whitespace-only
    description was sent to the API as the prompt.
    """
    with patch("crewai_tools.tools.dalle_tool.dalle_tool.OpenAI") as mock_client:
        result = DallETool()._run(**kwargs)

    assert result == "Image description is required."
    mock_client.assert_not_called()


def test_valid_image_description_still_generates() -> None:
    with patch("crewai_tools.tools.dalle_tool.dalle_tool.OpenAI") as mock_client:
        generate = mock_client.return_value.images.generate
        generate.return_value.data = [
            MagicMock(url="https://example.com/img.png", revised_prompt="a cat")
        ]

        result = DallETool()._run(image_description="a cat")

    generate.assert_called_once_with(
        model="dall-e-3",
        prompt="a cat",
        size="1024x1024",
        quality="standard",
        n=1,
    )
    assert '"image_url": "https://example.com/img.png"' in result

import json
from types import SimpleNamespace
from unittest.mock import patch

from crewai_tools.tools.dalle_tool import dalle_tool
from crewai_tools.tools.dalle_tool.dalle_tool import DallETool


def _run_with_images(count: int, **tool_kwargs: object) -> str:
    response = SimpleNamespace(
        data=[
            SimpleNamespace(
                url=f"https://img/{index}.png", revised_prompt=f"prompt {index}"
            )
            for index in range(count)
        ]
    )
    with patch.object(dalle_tool, "OpenAI") as mock_client_cls:
        mock_client_cls.return_value.images.generate.return_value = response
        tool = DallETool(**tool_kwargs)  # type: ignore[arg-type]
        return tool._run(image_description="three cats")


def test_single_image_keeps_original_output_shape() -> None:
    result = json.loads(_run_with_images(1))

    assert result == {
        "image_url": "https://img/0.png",
        "image_description": "prompt 0",
    }


def test_multiple_images_are_all_returned() -> None:
    """n > 1 must not silently drop every image after the first."""
    result = json.loads(_run_with_images(3, model="gpt-image-1", n=3))

    assert result == {
        "images": [
            {"image_url": f"https://img/{index}.png", "image_description": f"prompt {index}"}
            for index in range(3)
        ]
    }


def test_no_images_reports_failure() -> None:
    with patch.object(dalle_tool, "OpenAI") as mock_client_cls:
        mock_client_cls.return_value.images.generate.return_value = SimpleNamespace(
            data=[]
        )
        tool = DallETool()

        assert tool._run(image_description="a cat") == "Failed to generate image."


def test_missing_description_does_not_call_api() -> None:
    with patch.object(dalle_tool, "OpenAI") as mock_client_cls:
        tool = DallETool()

        assert tool._run() == "Image description is required."
        mock_client_cls.return_value.images.generate.assert_not_called()

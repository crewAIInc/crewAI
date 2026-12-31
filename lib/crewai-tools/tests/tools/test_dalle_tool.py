import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from crewai_tools.tools.dalle_tool.dalle_tool import DallETool


def test_all_generated_images_are_returned_when_n_is_greater_than_one() -> None:
    """Images 2..n are billed for; they must not be silently discarded."""
    data = [
        SimpleNamespace(url=f"https://img.example/{i}.png", revised_prompt=f"p{i}")
        for i in (1, 2, 3)
    ]
    client = MagicMock()
    client.images.generate.return_value = SimpleNamespace(data=data)

    with patch(
        "crewai_tools.tools.dalle_tool.dalle_tool.OpenAI", return_value=client
    ):
        result = json.loads(DallETool(n=3)._run(image_description="a cat"))

    assert result["image_url"] == "https://img.example/1.png"
    assert [image["image_url"] for image in result["images"]] == [
        "https://img.example/1.png",
        "https://img.example/2.png",
        "https://img.example/3.png",
    ]

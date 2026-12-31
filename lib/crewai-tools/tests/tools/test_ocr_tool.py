from pathlib import Path
from unittest.mock import MagicMock

import pytest

from crewai_tools import OCRTool


def test_without_an_llm_it_reads_with_gpt_6_luna_at_the_default_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GPT-6 Luna rejects any temperature but the default with a 400."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    llm = OCRTool().llm

    assert llm.model == "gpt-6-luna"
    assert llm.temperature is None


@pytest.mark.parametrize(
    ("filename", "mime_type"),
    [
        ("scan.png", "image/png"),
        ("scan.jpg", "image/jpeg"),
        ("scan.webp", "image/webp"),
    ],
)
def test_local_image_data_uri_uses_the_files_media_type(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, filename: str, mime_type: str
) -> None:
    """A PNG must not be sent to the vision API labelled as image/jpeg."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    image = tmp_path / filename
    image.write_bytes(b"fake-image-bytes")
    tool = OCRTool()
    tool.llm = MagicMock()  # type: ignore[assignment]
    tool.llm.call.return_value = "text"

    assert tool._run(image_path_url=str(image)) == "text"

    messages = tool.llm.call.call_args.kwargs["messages"]
    url = messages[1]["content"][0]["image_url"]["url"]
    assert url.startswith(f"data:{mime_type};base64,")

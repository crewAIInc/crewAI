from pathlib import Path
from unittest.mock import MagicMock

from crewai_tools import OCRTool
import pytest


def test_local_image_data_uri_uses_file_media_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A local PNG is announced as image/png in the data URI, not image/jpeg."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "picture.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    llm = MagicMock()
    llm.call.return_value = "extracted text"
    tool = OCRTool.model_construct(llm=llm)

    assert tool._run(image_path_url="picture.png") == "extracted text"

    sent_url = llm.call.call_args.kwargs["messages"][1]["content"][0]["image_url"][
        "url"
    ]
    assert sent_url.startswith("data:image/png;base64,")


def test_without_an_llm_it_reads_with_gpt_6_luna_at_the_default_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GPT-6 Luna rejects any temperature but the default with a 400."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    llm = OCRTool().llm

    assert llm.model == "gpt-6-luna"
    assert llm.temperature is None
